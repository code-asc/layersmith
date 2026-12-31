"""Runs a model once on 4 tokens and writes down every step it takes."""
import contextlib
import copy
import inspect
import json
import math
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode
from tqdm.auto import tqdm

from .loading import _download
from .source import _read_code, _run

# ---------------------------------------------------------------- small helpers
def _n(x):
    return f"{x:,}"


def _big(x):
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if x >= size:
            return f"{x / size:.2f}{unit}"
    return str(x)


def _amount(x, bits=None):
    """1.05M parameters, 2.1 MB. The size is for weights of this many bits, or as they were loaded."""
    n = x["n"]
    size = _bytes(n * bits / 8 if bits else x["b"]).replace(" ", "\u00a0")
    return f"{_n(n) if n < 10_000 else _big(n)} parameter{'s' * (n != 1)}, {size}"


def _bytes(x):
    for size, unit in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")):
        if x >= size:
            return f"{x / size:.{0 if x >= 100 * size else 1}f} {unit}"
    return f"{x:.0f} B"


def _cfg(cfg, *names, default=None):
    for name in names:
        try:
            value = getattr(cfg, name, None)
        except Exception:           # a setting that differs per block has no single value
            continue
        if value is not None:
            return value
    return default


def _io(m):
    """(inputs, outputs) of a linear layer, else None. Handles GPT-2's Conv1D."""
    if hasattr(m, "in_features") and hasattr(m, "out_features"):
        return int(m.in_features), int(m.out_features)
    if type(m).__name__ == "Conv1D" and hasattr(m, "weight"):
        return int(m.weight.shape[0]), int(m.weight.shape[1])
    return None


def _numel(p):
    """How many numbers a weight holds. bitsandbytes packs two 4-bit numbers into one byte."""
    return p.numel() * (2 * p.element_size() if type(p).__name__ == "Params4bit" else 1)


def _count(m):
    return sum(_numel(p) for p in m.parameters())


def _tally(params):
    """How many parameters these are, and the bytes they take in the type they were loaded in."""
    params = list(params)
    return {"n": sum(map(_numel, params)), "b": sum(p.numel() * p.element_size() for p in params)}


def _loaded_as(model):
    """The types of the weights, the most common one first, such as bfloat16."""
    kinds = {}
    for p in model.parameters():
        kind = "4-bit" if type(p).__name__ == "Params4bit" else str(p.dtype).removeprefix("torch.")
        kinds[kind] = kinds.get(kind, 0) + _numel(p)
    top = sorted(kinds, key=kinds.get, reverse=True)
    return " and ".join(k for k in top[:2] if kinds[k] * 100 >= sum(kinds.values()))


def _is_norm(m):
    # a class can have "norm" in the name of its model, as in RobertaPreLayerNormAttention
    return "norm" in type(m).__name__.lower() and not any(_io(x) for x in m.modules())


def _norm_name(m):
    c = type(m).__name__.lower()
    return "RMSNorm" if "rms" in c or "t5layernorm" in c else "LayerNorm" if "layernorm" in c else type(m).__name__


def _act_name(raw):
    raw = str(raw or "").lower()
    if "silu" in raw or "swish" in raw:
        return "SiLU"
    if "gelu" in raw:
        return "GELU"
    if "relu" in raw:
        return "ReLU"
    return raw or "activation"


def _tensor(x):
    if isinstance(x, (tuple, list)):
        x = x[0] if x else None
    if hasattr(x, "last_hidden_state"):
        x = x.last_hidden_state
    return x if torch.is_tensor(x) else None


def _copy(x):
    x = _tensor(x)
    return None if x is None or not x.is_floating_point() else x.detach().float().cpu().reshape(-1, x.shape[-1])


def _exact(x):
    """In 64 bits. Apple GPUs do not have those, so their numbers are taken to the CPU first."""
    x = x.detach()
    return (x.cpu() if x.device.type == "mps" else x).double()


def _is(a, b):
    """The very same numbers? NaN counts as equal to NaN."""
    return a is not None and b is not None and a.shape == b.shape and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))


def _finite(x):
    return x is not None and bool(torch.isfinite(x).all())


def _same_memory(a, b):
    return a is not None and b is not None and a.device == b.device and a.shape == b.shape and a.data_ptr() == b.data_ptr()


def _factor(total, before, added):
    """How strongly `added` was added to `before`. The middle value, so a few huge numbers cannot mislead."""
    big = added.abs() >= added.abs().median()
    return ((total - before)[big] / added[big]).median().item() if big.any() and added.abs().max() > 0 else 1.0


_ratio = lambda a, b: a // b if a % b == 0 else a / b


def _groups(heads, kv):
    """How the Q heads share the K, V heads. Very many heads are drawn in part, and the rest is counted."""
    each = heads // kv
    drawn = kv if heads <= (64 if each == 1 else 128) else max(1, min(kv, 48 // each))
    text = "" if each == 1 else f"{kv} group{'s' * (kv > 1)} × {each} Q heads"
    return {"groups": kv, "each": each, "drawn": drawn, "text": text,
            "why": "" if each == 1 else "each group shares 1 K, V head" if kv > 1 else "the group shares 1 K, V head",
            "more": f"and {kv - drawn} more like these" if drawn < kv else ""}


def _box(kind, title, sub="", mods=()):
    """kind decides the orange colour: same kind = built the same way."""
    info = []
    for path, m in mods:
        io = _io(m)
        w = getattr(m, "weight", None)
        shape = f"{_n(io[0])} → {_n(io[1])}" if io else (
            " × ".join(_n(s) for s in w.shape) if torch.is_tensor(w) else "")
        info.append({"path": path, "cls": type(m).__name__, "shape": shape, "n": _count(m)})
    return {"kind": kind, "title": title, "sub": sub, "info": info}


# ---------------------------------------------------------------- reading a model
def _find_blocks(model):
    best = None
    for name, m in model.named_modules():
        if not isinstance(m, nn.ModuleList) or len(m) == 0:
            continue
        if re.search(r"vision|visual|image|audio|speech|expert|connector|perceiver|resampler|projector", name):
            continue
        inside = list(m[0].children())
        if len(inside) == 1 and isinstance(inside[0], nn.ModuleList):       # T5 keeps the parts of a block in a list of their own
            inside = list(inside[0])
        if len(inside) < 2:
            continue
        size = _count(m)
        if best is None or size > best[2]:
            best = (name, m, size)
    if best is None:
        raise ValueError(f"{type(model).__name__}: could not find its list of blocks")
    return best[0], best[1]


class _Joined(nn.Module):
    """One block of a model that keeps its blocks in several lists. The model runs its parts itself; this only passes on where it starts and ends."""

    def __init__(self, parts, home):
        super().__init__()
        for name, m in parts:
            self.add_module(name, m)
        self.__dict__["home"] = home            # not a part of the block
        self.training = home.training

    def forward(self, hidden_states):
        raise NotImplementedError

    def begins(self, x):
        self.x = (x,)
        for n, f in list(self._forward_pre_hooks.items()):
            f(self, self.x, {}) if n in self._forward_pre_hooks_with_kwargs else f(self, self.x)

    def ends(self, out):
        for n, f in list(self._forward_hooks.items()):
            f(self, self.x, {}, out) if n in self._forward_hooks_with_kwargs else f(self, self.x, out)
        self.x = None


@contextlib.contextmanager
def _whole_blocks(model):
    """While the model is read, a model that keeps attention, norms and MLPs in lists of their own, such as XLM, gets a list of whole blocks."""
    name, blocks = _find_blocks(model)
    beside = _split_over(model, blocks)
    home = model.get_submodule(name.rpartition(".")[0])
    lists = {n: c for n, c in home.named_children() if c is blocks or n in beside}
    order = _running_order(model, lists) if beside else None
    if not order:
        yield
        return
    children, handles = dict(home._modules), []
    whole = nn.ModuleList(_Joined([(n, lists[n][i]) for n in order], home) for i in range(len(blocks)))
    now = [None]

    def begin(i, a, k):
        x = _tensor(a) if a else next(iter(_flat(k)))
        if now[0] is not None:
            whole[now[0]].ends(x)
        now[0] = i
        whole[i].begins(x)

    def end(out):
        i, now[0] = now[0], None
        whole[i].ends(_tensor(out))
    try:
        handles.append(home.register_forward_pre_hook(lambda m, a: now.__setitem__(0, None)))
        handles.append(home.register_forward_hook(lambda m, a, o: end(o)))
        for i, m in enumerate(lists[order[0]]):
            handles.append(m.register_forward_pre_hook(lambda m, a, k, i=i: begin(i, a, k), with_kwargs=True))
        title = next(n for n in ("blocks", "whole_blocks", "layersmith_blocks") if not hasattr(home, n))
        home._modules.clear()
        for n, c in children.items():
            if n in lists:
                home.__dict__[n] = c            # the model still finds its lists
                home._modules.setdefault(title, whole)
            else:
                home._modules[n] = c
        yield
    finally:
        for h in handles:
            h.remove()
        for n in lists:
            home.__dict__.pop(n, None)
        home._modules.clear()
        home._modules.update(children)


def _running_order(model, lists):
    """The names of the lists in the order in which each block uses them. None if they do not take turns, block by block."""
    ran, handles = [], []
    for n, c in lists.items():
        for i, m in enumerate(c):
            handles.append(m.register_forward_pre_hook(lambda m, a, n=n, i=i: ran.append((i, n))))
    training = [m for m in model.modules() if m.training]
    try:
        model.eval()
        with torch.no_grad():
            table = model.get_input_embeddings().weight
            _run(model, torch.tensor([[11, 25, 7, 42]], device=table.device) % table.shape[0])
    except Exception:
        return None
    finally:
        for h in handles:
            h.remove()
        for m in training:
            m.training = True
    order = [n for i, n in ran if i == 0]
    count = len(next(iter(lists.values())))
    return order if sorted(order) == sorted(lists) and ran == [(i, n) for i in range(count) for n in order] else None


@contextlib.contextmanager
def _apart(blocks):
    """Gives [the first place of the block that stands at each place]. The same block can be in the list twice, for example after pruning.

    While the model is read, a repeated block is replaced by a copy that uses the very same weights, so that every place can be followed.
    """
    first, was = {}, list(blocks)
    same = [first.setdefault(id(b), i) for i, b in enumerate(was)]
    try:
        for i, b in enumerate(was):
            if same[i] != i:
                try:
                    blocks[i] = copy.deepcopy(b, {id(t): t for t in (*b.parameters(), *b.buffers())})
                except Exception:           # cannot be copied: it is read as one block that runs several times
                    blocks[i] = b
        yield same
    finally:
        for i, b in enumerate(was):
            if blocks[i] is not b:
                blocks[i] = b


def _repeats(same):
    """In words: how many of the blocks are different ones. None if all are."""
    kinds = {i: same.count(i) for i in dict.fromkeys(same)}
    if len(kinds) == len(same):
        return None
    if len(kinds) == 1:
        return f"only one block, used {len(same)} times"
    times = set(kinds.values())
    return f"only {len(kinds)} different ones" + (f", each used {times.pop()} times" if len(times) == 1 else "")


def _signature(block):
    return tuple((n, type(m).__name__, _io(m)) for n, m in block.named_modules()) + tuple(
        (n, tuple(p.shape)) for n, p in block.named_parameters())


class _Weight(nn.Module):
    """A weight that a model multiplies the tokens with itself, without a layer around it, as XLNet does. It does the work of a Linear."""

    def __init__(self, weight, sizes):
        super().__init__()
        self.weight = weight
        if sizes:
            self.in_features, self.out_features = sizes


def _name_weights(w, attn):
    """Turn the steps that multiply the tokens with a bare weight into layers with the name of that weight."""
    names = {id(p): n for n, p in attn.named_parameters(recurse=False)}
    for e in w.events:
        given = [i for i in e["ins"] if "x" in w.tags[i]]
        bare = [i for i in e["ins"] if id(w.keep[i]) in names and w.keep[i].dim() > 1]
        if e["m"] is not None or len(given) != 1 or len(bare) != 1 or len(e["ins"]) != 2 or e["name"] not in ("einsum", "matmul", "__matmul__", "mm"):
            continue
        weight = w.keep[bare[0]]
        if e.get("eq"):
            sides, _, to = e["eq"].replace(" ", "").partition("->")
            letters = dict(zip(e["ins"], sides.split(",")))
            if "." in e["eq"] or len(letters) != 2 or not to:
                continue
            size = dict(zip(letters[bare[0]], weight.shape))
            sizes = [math.prod(v for k, v in size.items() if (k in to) == out) for out in (False, True)]
        elif weight.dim() == 2:
            sizes = weight.shape[::1 if e["ins"][1] == bare[0] else -1]
        else:
            continue
        e.update(m=_Weight(weight, sizes), path=f"{w.path}.{names[id(weight)]}")


def _product(w, e):
    """Work out a matmul or an einsum of two results again."""
    a, b = (_exact(w.keep[n]).nan_to_num() for n in e["ins"][:2])
    return torch.einsum(e["eq"], a, b) if e.get("eq") else a @ b


# ---------------------------------------------------------------- watching one part run
ACTS = r"silu|swish|gelu|elu|tanh|sigmoid|softplus|^mish"


def _shape(shape):
    """Size of a result without the batch, e.g. 4 × 768 for 4 tokens."""
    shape = tuple(shape)
    return " × ".join(_n(v) for v in (shape[1:] if len(shape) > 1 and shape[0] == 1 else shape))


def _flat(x):
    if torch.is_tensor(x):
        return [x]
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (tuple, list)):
        return [t for y in x for t in _flat(y)]
    return []


def _is_act(m):
    # a few have a handful of learned numbers, such as PReLU
    return not list(m.children()) and _count(m) < 9 and bool(re.search(ACTS, type(m).__name__.lower()))


def _is_distances(name, m):
    """A table with a learned number for every distance between two tokens and every head. It is added to the scores."""
    return isinstance(m, nn.Embedding) and bool(re.search(r"relative_(attention|position)?_?bias", _last(name or "").lower()))


class _Watch(TorchFunctionMode):
    """Notes every layer and tensor operation inside one attention or MLP, and which
    result feeds which step. That gives the real order, not a guessed one."""

    def __init__(self, whose=None):
        super().__init__()
        self.on, self.depth, self.pending = False, 0, None
        self.learned = False    # does the model learn a number for every distance between two tokens, as T5 does?
        self.whose = whose      # for a whole block: finds the part whose code is running
        self.made = {}          # memory of the K and V of every block so far: (block, the tensor, so that it stays alive)

    def start(self, module, args, kwargs, path, block=None):
        self.on, self.depth, self.path, self.block, self.source = True, 0, path, block, {}
        self.ids, self.keep, self.shared = {}, [], {}
        self.owner = {id(p): (n, m) for n, m in module.named_modules() if n for p in m.parameters(recurse=False)}
        self.tags, self.shapes, self.maker, self.events, self.calls = [], [], [], [], []
        try:
            named = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
        except (TypeError, ValueError):
            named = {f"arg{i}": a for i, a in enumerate(args)} | kwargs
        named = dict(named)
        named.update(named.pop("kwargs", {}) or {})
        for i, (key, value) in enumerate(named.items()):
            low = key.lower()
            tag = ("table" if low == "position_bias" and self.learned else "alibi" if "alibi" in low or low == "position_bias" else "pos" if re.search(r"position|rotary|freqs|cos|sin", low)
                   else "mask" if "mask" in low else "residual" if "residual" in low
                   else "x" if i == 0 or re.search(r"hidden|query|^(x|[qkv]|key|value|key_states|value_states)$", low) and "past" not in low else "other")
            for t in _flat(value):
                self.node(t, {tag})

    def node(self, t, tags=None, maker=None):
        if tags is None:
            if id(t) in self.ids:
                return self.ids[id(t)]
            tags = {"param"} if isinstance(t, nn.Parameter) else {"other"}
        n = len(self.tags)
        self.ids[id(t)] = n
        self.keep.append(t)
        where = self.memory(t)          # asked only now: this is a tensor operation too, and would come back here
        self.shared.setdefault(where, []).append(t)
        if maker is None and where in self.made:        # K or V that an earlier block made
            tags, self.source[n] = {"x", "kv"}, self.made[where][0]
        self.tags.append(frozenset(tags))
        self.shapes.append(tuple(t.shape))
        self.maker.append(maker)
        return n

    @staticmethod
    def memory(t):
        try:
            return t.untyped_storage()._cdata
        except Exception:
            return id(t)

    def add(self, name, ins, out, target=None, **more):
        outs = _flat(out)
        if target is not None:      # written in place: every view of that memory changed too
            views = {id(t): t for t in self.shared.get(self.memory(target), [])}
            outs, ins = [target] + [t for t in views.values() if t is not target], ins + [
                self.ids[i] for i in views if i in self.ids]
        if not outs:
            return
        # a step that hands back the very same tensor did nothing (unless it is in-place)
        if not name.endswith("_") and target is None and all(self.ids.get(id(t)) in ins for t in outs):
            return
        tags = frozenset().union(*(self.tags[i] for i in ins)) if ins else {"other"}
        if more.get("m") is not None and "rotary" in name.lower():      # it may be handed the tokens, but only makes angles
            tags = frozenset({"pos"})
        if _is_distances(more.get("path"), more.get("m")):
            tags = frozenset({"table"})
        i = len(self.events)
        ev = {"i": i, "name": name, "ins": ins, "m": None, "path": None, **more}
        self.events.append(ev)
        ev["outs"] = [self.node(t, tags, i) for t in outs]

    def weights(self, chain):
        """The ids of the weights that these steps read, also through steps that only touch weights."""
        todo, seen = [n for e in chain for n in e["ins"] if "param" in self.tags[n]], set()
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            if self.maker[n] is not None:
                todo += [k for k in self.events[self.maker[n]]["ins"] if "param" in self.tags[k]]
        return {id(self.keep[n]) for n in seen}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if not self.on or self.depth:
            return func(*args, **kwargs)
        ins = [self.node(t) for t in _flat([args, kwargs])]
        out = func(*args, **kwargs)
        name = getattr(func, "__name__", str(func))
        more = {}
        if (name.endswith("_") and not name.endswith("__")) or name == "__setitem__" or re.fullmatch(r"__i[a-z]+__", name):
            more["target"] = args[0] if args else next(iter(_flat(kwargs)), None)
        if name == "scaled_dot_product_attention":
            get = lambda i, key: args[i] if len(args) > i else kwargs.get(key)
            more = {"qkv": [self.node(get(i, k)) for i, k in enumerate(("query", "key", "value"))],
                    "masked": get(3, "attn_mask") is not None or bool(get(5, "is_causal")), "scale": get(6, "scale"),
                    "mask": get(3, "attn_mask"), "causal": bool(get(5, "is_causal"))}
        if name == "einsum" and args and isinstance(args[0], str):
            more["eq"] = args[0]
        if self.whose:
            more["owner"] = self.whose(None)
        self.add(name, ins, out, **more)
        return out

    # called by hooks on the layers inside the part
    def enter(self, path, m, args, kwargs):
        if self.on:
            if not self.depth:
                self.calls.append((path, m))
                self.pending = [self.node(t) for t in _flat([args, kwargs])], self.whose and self.whose(m)
            self.depth += 1

    def leave(self, path, m, out):
        if self.on:
            self.depth -= 1
            if not self.depth:
                (ins, owner), self.pending = self.pending, None
                self.add(type(m).__name__, ins, out, m=m, path=path, **({"owner": owner} if self.whose else {}))

    def origin(self, node):
        """The block that made this K or V, or None if this block made it."""
        seen, todo = set(), [node]
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            if n in self.source:
                return self.source[n]
            if self.maker[n] is not None and "kv" in self.tags[n]:
                todo += self.events[self.maker[n]]["ins"]
        return None

    # ---- reading the notes
    def before(self, node):
        """Every step that this result really depends on, in the order they ran."""
        seen, todo = set(), [node]
        while todo:
            e = self.maker[todo.pop()]
            if e is not None and e not in seen:
                seen.add(e)
                todo += self.events[e]["ins"]
        return [self.events[e] for e in sorted(seen) if "x" in self.tags[self.events[e]["outs"][0]]]

    def layers(self):
        """All layers in the order they ran, also those used through their weights only."""
        out = []
        for e in self.events:
            if e["m"] is not None:
                out.append((e["path"], e["m"]))
                continue
            for i in e["ins"]:
                if "param" in self.tags[i] and id(self.keep[i]) in self.owner:
                    n, m = self.owner[id(self.keep[i])]
                    out.append((f"{self.path}.{n}", m))
            if re.search(ACTS, e["name"]):
                out.append((f"{self.path}: {e['name']}", e["name"]))
        return out

    def after(self, node):
        reach, out = {node}, set()
        for e in self.events:
            if any(i in reach for i in e["ins"]):
                out.add(e["i"])
                reach.update(e["outs"])
        return out


def _merge(a, b):
    """Shortest list that contains both lists in their own order."""
    L = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            L[i][j] = L[i + 1][j + 1] + 1 if a[i] == b[j] else max(L[i + 1][j], L[i][j + 1])
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i]); i += 1; j += 1
        elif L[i + 1][j] >= L[i][j + 1]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    return out + a[i:] + b[j:]




def _last(path):
    """The last name in a path. A number alone says nothing, so it keeps the name of its list."""
    way = path.split(".")
    return ".".join(way[-2:]) if way[-1].isdigit() and len(way) > 1 else way[-1]


_arrow = lambda m: "{} → {}".format(*_io(m))


def _ran(path, events):
    names = list(dict.fromkeys(e["name"].strip("_") for e in events))
    return [{"path": path, "cls": "ran as: " + ", ".join(names), "shape": ""}]


def _generic(path, calls, label):
    """No known pattern: just list the layers, in the order they ran."""
    rows, seen = [], set()
    for p, m in calls:
        if isinstance(m, str):
            if p not in seen:
                rows.append({"k": "x:" + m, "d": _box("x:" + m, _act_name(m), "bends the values")})
            seen.add(p)
            continue
        if p in seen or re.search(r"dropout|identity|rotary", type(m).__name__.lower()):
            continue
        seen.add(p)
        name = _norm_name(m) if _is_norm(m) else _act_name(type(m).__name__) if _is_act(m) else _last(p)
        w = getattr(m, "weight", None)
        sub = _arrow(m) if _io(m) else type(m).__name__ + (" " + " × ".join(map(str, w.shape)) if torch.is_tensor(w) and not _is_norm(m) else "")
        rows.append({"k": "x:" + _last(p), "d": _box("x:" + name, name, sub, [(p, m)])})
    return [{"k": "label", "d": {"label": label, "kind": label}}] + rows


def _measured_root(w, score, soft, table=0):
    """What Q·K is divided by before the softmax, squared, read from the numbers. None if they do not agree on one."""
    try:
        points = _product(w, score)
        given = _exact(w.keep[next(i for i in soft["ins"] if "x" in w.tags[i])]).reshape(points.shape) - table
        big = (given > -1e3) & (points.abs() > points.abs().max() * 0.05)
        share = (given[big] / points[big])
        middle = share.median()
        if middle <= 0 or not bool(((share - middle).abs() < 2e-2 * middle).all()):
            return None
        root = float(middle) ** -2
        return round(root) if abs(root - round(root)) < 0.02 * root else round(root, 2)
    except Exception:
        return None


def _with_earlier(w, q, root):
    """The divisor for the text, if Q was already divided by a plain number before it met K."""
    if root != 1:
        return root
    for e in w.before(q):
        if e["m"] is None and re.fullmatch(_MUL, _bare(e["name"])) and len(e["ins"]) == 1:
            a, b = (_exact(w.keep[n]) for n in (e["ins"][0], e["outs"][0]))
            big = b.abs() >= b.abs().median()
            root *= float((a[big] / b[big]).median()) ** 2
    return round(root) if abs(root - round(root)) < 0.02 * root else round(root, 2)


def _attention_adds_up(w, core, parts, root, out, table=0):
    """Work the attention out again from the Q, K and V that were found. True if the result is what the model got."""
    close = lambda a, b: a.shape == b.shape and bool(torch.isclose(a, b, rtol=2e-2, atol=2e-2 * float(b.abs().max()) + 1e-6).all())
    num = lambda x: _exact(x).nan_to_num()
    real = num(w.keep[out])
    if core:
        q, k, v = (num(w.keep[n]) for n in core["qkv"])
        if k.shape[-3] != q.shape[-3]:
            k, v = (x.repeat_interleave(q.shape[-3] // x.shape[-3], -3) for x in (k, v))
        points = q @ k.transpose(-1, -2) / math.sqrt(root)
        mask = core["mask"]
        if mask is not None:
            mask = mask.to(points.device)
            points = points.masked_fill(~mask, -math.inf) if mask.dtype == torch.bool else points + mask.double()
        elif core["causal"]:
            points = points.masked_fill(torch.ones(points.shape[-2:], dtype=torch.bool, device=points.device).triu(1), -math.inf)
        return close(points.softmax(-1).nan_to_num() @ v, real)
    q, score, soft, weigh, v = parts
    if any(e["name"].strip("_") not in ("matmul", "bmm") and not e.get("eq") for e in (score, weigh)):
        return None
    given = _exact(w.keep[next(i for i in soft["ins"] if "x" in w.tags[i])])
    points = (_product(w, score) / math.sqrt(root)).reshape(given.shape)
    gap = given - table - points
    if not bool(((gap.abs() <= 2e-2 * points.abs().max() + 1e-6) | (gap < -1e3)).all()):
        return False
    share = given.softmax(-1).nan_to_num()
    value = num(w.keep[v])
    if weigh.get("eq"):
        pair = [share.reshape(w.shapes[n]) if n != v else value for n in weigh["ins"][:2]]
        return close(torch.einsum(weigh["eq"], *pair), real)
    return close(share.reshape(*value.shape[:-2], *share.shape[-2:]) @ value, real)


def _rest_adds_up(w, soft, v, out, weigh=None):
    if weigh is not None and weigh.get("eq"):
        mine, real = _product(w, weigh), _exact(w.keep[out]).nan_to_num()
        return bool(((mine - real).abs() <= 2e-2 * real.abs().max() + 1e-6).all())
    share, value, real = (_exact(w.keep[n]).nan_to_num() for n in (soft["outs"][0], v, out))
    share = share[..., :value.shape[-2]].reshape(*value.shape[:-2], -1, value.shape[-2])        # a sink has a column of its own
    mine = share @ value
    return mine.shape == real.shape and bool(((mine - real).abs() <= 2e-2 * real.abs().max() + 1e-6).all())


def _extra_scores(w, path, attn, core, eager, qkv, proof):
    """What is done to the scores besides Q·K, the divisor and the mask, as a box. None if there is nothing."""
    own = {e["i"] for n in qkv for e in w.before(n)}
    if core:
        n = next((w.ids[id(core["mask"])] for _ in "x" if core["mask"] is not None and id(core["mask"]) in w.ids), None)
        if n is None or not w.tags[n] & {"x", "param"}:
            return None
        steps = [e for e in w.before(n) if e["i"] not in own]
    elif proof is False:
        score, soft = eager
        steps = [e for e in w.before(soft["outs"][0]) if e["i"] not in own and e is not score and e is not soft and e not in w.before(score["outs"][0])]
    else:
        return None
    names = {id(p): n for n, p in attn.named_parameters(recurse=False)}
    learned = sorted({names[id(w.keep[i])] for e in steps + w.events for i in e["ins"]
                      if id(w.keep[i]) in names and (e in steps or e["i"] not in own and (not eager or e["i"] < eager[1]["i"]))})
    text = _steps(steps, w.tags, w.shapes)
    if not text:
        return None
    box = _box("extra", "Extra step in the scores", text + (f"\nlearned: {', '.join(learned[:3])}" if learned and not core else ""),
               [(e["path"], e["m"]) for e in steps if e["m"] is not None])
    box["info"] = box["info"] or _ran(path, steps)
    return box


def _drawn(rows):
    """The paths of all layers that have a box. A box for arithmetic names the layer around it, but does not draw what is inside."""
    return [i["path"] for r in rows for d in [r["d"], *(r["d"].get("pair") or [])] if d for i in d.get("info", ()) if not i["cls"].startswith("ran as")]


def _draw_side_paths(w, got, result):
    """Boxes for layers that work next to Q, K and V, such as a gate on the result, placed where they join the rest."""
    there = _drawn(got["rows"])
    fresh = lambda p: not any(p == y or p.startswith(y + ".") for y in there)

    def uses(e):
        """The layers without a box that this step runs, or whose weights it reads."""
        if e["m"] is not None:
            return [(e["path"], e["m"])] if _count(e["m"]) and fresh(e["path"]) else []
        found = {}
        read = w.weights([{"ins": [n for n in e["ins"] if "x" not in w.tags[n]]}])      # its own weights, not those behind the tokens it gets
        for p in [p for p in w.owner if p in read]:         # always in the same order, so that equal blocks look equal
            name, m = w.owner.get(p, ("", None))
            if m is None or not fresh(f"{w.path}.{name}"):
                continue
            if not list(m.children()):
                found[f"{w.path}.{name}"] = m
            else:                       # a weight that a group of layers holds itself
                weight = next(((n, q) for n, q in m.named_parameters(recurse=False) if id(q) == p), None)
                if weight and fresh(f"{w.path}.{name}.{weight[0]}"):
                    found[f"{w.path}.{name}.{weight[0]}"] = _Weight(weight[1], None)
        return list(found.items())
    chain = w.before(result)
    layers_of = {e["i"]: uses(e) for e in chain}
    todo = [e for e in chain if layers_of[e["i"]]]
    core = next((e["i"] for e in chain if "qkv" in e or e["name"].lower() == "softmax"), None)
    # where Q meets K, and where the scores meet V: nothing next to the attention goes on behind these
    meets = {e["i"] for e in chain if e["m"] is None and e["name"].strip("_") in ("matmul", "bmm", "baddbmm", "einsum") and core is not None
             and sum("x" in w.tags[n] for n in e["ins"]) >= 2 and not layers_of[e["i"]]}
    sides = []                      # [events, all results made by them, the step where it joins the rest]
    for e in todo:
        side = next((s for s in sides if any(n in s[1] for n in e["ins"])), None)
        if side is None:
            side = [[], set(), None]
            sides.append(side)
        side[0].append(e)
        side[1].update(e["outs"])
        side[2] = None
        for x in chain:             # what happens to its result alone, up to the first step that also reads something else
            if x["i"] > e["i"] and any(n in side[1] for n in x["ins"]) and x not in side[0]:
                if x in todo:
                    break
                others = [n for n in x["ins"] if n not in side[1] and "x" in w.tags[n]]
                side[0].append(x)
                if others or "qkv" in x or x["i"] in meets:
                    side[2] = x
                    break
                side[1].update(x["outs"])
    found = [list({p: (p, m) for x in events for p, m in layers_of.get(x["i"], ())}.values()) for events, _, _ in sides]
    alone = [_last(l[0][0]) for l in found if len(l) == 1]
    for (events, _, joins), layers in zip(sides, found):
        names = list(dict.fromkeys(_last(p) for p, _ in layers))
        if len(names) == 1 and alone.count(names[0]) > 1:       # two of the same name: say k_sconv.conv1d and v_sconv.conv1d
            names = [layers[0][0][len(w.path) + 1:].partition(".")[2] or names[0]]
        title = ", ".join(names[:3]) + (", …" if len(names) > 3 else "")
        box = _box("side:" + title, title, _steps([x for x in events if "qkv" not in x], w.tags, w.shapes), layers)
        last = joins or events[-1]
        made = [x for x in events if x is not joins][-1]
        box["out"] = _shape(w.shapes[made["outs"][0]])
        early = core is not None and last["i"] <= core
        box["note"] = "Its result goes into the attention." if early else "It changes the result of the attention." if core is not None else ""
        rows = got["rows"]
        spot = next((n for n, r in enumerate(rows) if (r["k"] == "core" if early else r.get("at", -1) > last["i"])), len(rows))
        rows.insert(spot, {"k": "side:" + title, "d": box, "at": last["i"]})


def _read_odd_attention(w, path, attn, result):
    """Attention that is written in an unusual way: with bare weights, with the tokens in another place, or twice in one layer."""
    _name_weights(w, attn)
    got = _read_attention(w, path, attn, result, odd=True)
    if not got:
        return None
    again, n = [], got.pop("nth") + 1
    while True:                 # a second softmax over the same Q, K and V layers, such as the look-ahead of ProphetNet
        try:
            more = _read_attention(w, path, attn, result, n, odd=True)
        except Exception:
            break
        if not more:
            break
        n = more.pop("nth") + 1
        if more["proof"] is False:
            got["proof"] = False
        elif more["proof"] is None and got["proof"]:
            got["proof"] = None
        box = next(r["d"] for r in more["rows"] if r["k"] == "core")
        shape = box["out"].split(" × ")
        again.append({"k": f"core{len(again) + 2}", "d": box | {
            "title": "Attention once more, in each head", "sub": box["sub"] + "\nwith the same Q, K, V layers" + (f", {shape[0]} times side by side" if len(shape) > 3 else "")}})
    spot = next(i for i, r in enumerate(got["rows"]) if r["k"] == "core") + 1
    got["rows"][spot:spot] = again
    return got


def _distance_box(path, m):
    return _box("distance", "Distance table", f"{_last(path)}, {_n(m.weight.shape[0])} distances × {_n(m.weight.shape[1])} heads", [(path, m)])


def _read_attention(w, path, attn, result, nth=0, odd=False):
    """Turn the notes of one attention run into rows."""
    ev, adds = w.events, 0
    core = next((e for e in ev if "qkv" in e), None)
    if core:
        q, k, v = core["qkv"]
        inner, out_node = [core], core["outs"][0]
        masked, scale, alibi = core["masked"], core["scale"], False
        table = core["mask"] is not None and "table" in w.tags[w.node(core["mask"])]
        masked = masked and (not table or bool((core["mask"] < -1e3).any()))        # the table comes in through the mask
        root = round(scale ** -2) if scale else w.shapes[q][-1]
    else:
        softs = [e for e in ev if e["name"].lower() == "softmax" and "x" in w.tags[e["outs"][0]]]
        if nth >= len(softs):
            return None
        soft = softs[nth]
        across = lambda n: w.shapes[n][-2] == w.shapes[0][-2] or odd and w.shapes[n][-2] > 1 and math.prod(w.shapes[0][:-1]) % w.shapes[n][-2] == 0
        two = lambda e: e["name"] in ("matmul", "__matmul__", "bmm", "baddbmm", "einsum") and sum(
            "x" in w.tags[i] for i in e["ins"]) >= 2
        score = [e for e in w.before(soft["outs"][0]) if two(e)] if soft else []
        weigh = [e for e in ev if soft and e["i"] in w.after(soft["outs"][0]) and two(e)]
        # attention gives every token (row) a score for every token; a router's softmax does not
        if not score or not weigh or not across(score[-1]["outs"][0]):
            return _read_attention(w, path, attn, result, nth + 1, odd)
        score, weigh = score[-1], weigh[0]
        q, k = [i for i in score["ins"] if "x" in w.tags[i]][-2:]
        from_soft = {n for e in ev if e["i"] in w.after(soft["outs"][0]) for n in e["outs"]} | set(soft["outs"])
        v = next(i for i in weigh["ins"] if i not in from_soft)
        after_score = w.after(score["outs"][0]) | {score["i"]}
        inner = [e for e in w.before(weigh["outs"][0]) if e["i"] in after_score]
        out_node = weigh["outs"][0]
        used = frozenset().union(*(w.tags[i] for e in inner for i in e["ins"]))
        alibi, table = "alibi" in used, "table" in used
        masked = "mask" in used or any(e["name"].startswith("masked_fill") or e["name"] == "where" for e in inner)
        scaling = getattr(attn, "scaling", None)
        given = w.keep[next(i for i in soft["ins"] if "x" in w.tags[i])]
        masked = masked and bool((given < -1e3).any())      # a mask that hides nothing, only there for padding
        if table:               # what the table adds to the scores, so that the rest can be worked out
            added = {i for e in inner if re.fullmatch(_ADD, _bare(e["name"])) for i in e["ins"] if "table" in w.tags[i] and "x" not in w.tags[i]}
            adds = sum(_exact(w.keep[i]) for i in added)
        root = _measured_root(w, score, soft, adds) or (
            round(scaling ** -2) if isinstance(scaling, float) and 0 < scaling <= 1 else w.shapes[q][-1])

    try:
        proof = None if alibi else _attention_adds_up(w, core, None if core else (q, score, soft, weigh, v), root, out_node, adds)
    except Exception:           # an unusual form of the product: it cannot be worked out again
        proof = None
    extra = _extra_scores(w, path, attn, core, None if core else (score, soft), (q, k, v), proof)
    if not core and (proof is None or extra and proof is False):    # with the scores as they are, does the rest work out?
        try:
            proof = "rest" if _rest_adds_up(w, soft, v, out_node, weigh) else False
        except Exception:
            proof = None
    b, t = w.shapes[0][0], w.shapes[0][-2]
    if odd:                     # the tokens can stand first, or there can be more of them than the text has
        b, t = 1, w.shapes[score["outs"][0]][-2] if not core else math.prod(w.shapes[0][:-1])
    d = w.shapes[q][-1]
    size = lambda n: math.prod(w.shapes[n])
    lanes, layers, picked = {}, {}, {}
    kv, reuse = None, w.origin(k)
    for lane, node in (("Q", q), ("K", k), ("V", v)):
        chain = w.before(node)
        lin = [e for e in chain if e["m"] is not None and _io(e["m"])]
        if not lin and (lane == "Q" or reuse is None):
            return None
        cut = lin[-1]["i"] if lin else -1
        if lane != "Q" and reuse is None:
            for n in {node} | {n for e in chain if e["i"] > cut for n in e["outs"]}:
                w.made[w.memory(w.keep[n])] = (w.block, w.keep[n])
        layers[lane] = [e for e in chain if e["m"] is not None and e["i"] <= cut and (_io(e["m"]) or _is_norm(e["m"]))]
        steps = ["qkv"]
        for e in chain:
            x_in = [i for i in e["ins"] if "x" in w.tags[i]]
            key = None
            if e["i"] <= cut:           # still making Q, K, V; only a rotation can hide in here
                if any("pos" in w.tags[i] and "x" not in w.tags[i] for i in e["ins"]) and x_in:
                    key = "rope"
            elif e["m"] is not None:
                key = "qknorm" if _is_norm(e["m"]) else None if re.search(
                    r"dropout|identity", e["name"].lower()) else "x:" + _last(e["path"])
            elif x_in and any("pos" in w.tags[i] and "x" not in w.tags[i] for i in e["ins"]):
                key = "rope"
            elif x_in and len(w.shapes[x_in[0]]) <= 3 and len(w.shapes[e["outs"][0]]) >= 4:
                key = "heads"
            elif x_in and size(e["outs"][0]) > size(x_in[0]) and e["name"] in (
                    "expand", "repeat", "repeat_interleave", "expand_as", "broadcast_to", "tile"):
                key = "repeat"
                if lane == "K":
                    kv = size(x_in[0]) // (b * t * d)
            if e["i"] == cut and isinstance(e["m"], _Weight) and len(w.shapes[e["outs"][0]]) > len(w.shapes[x_in[0]]):
                key = "heads"           # the weight itself makes the heads
            if key:
                picked.setdefault(key, {}).setdefault(lane, []).append(e)
                if key not in steps:
                    steps.append(key)
        lanes[lane] = steps
    heads = size(q) // (b * t * d)
    kv = kv or size(k) // (b * t * d)

    # line the Q, K and V paths up; a step they reach at different moments gets two rows
    order, at, plan = _merge(_merge(lanes["Q"], lanes["K"]), lanes["V"]), dict.fromkeys("QKV", 0), []
    for key in order:
        on = [l for l in "QKV" if at[l] < len(lanes[l]) and lanes[l][at[l]] == key]
        for l in on:
            at[l] += 1
        plan.append((key, on))
    say = lambda on: on[0] if len(on) == 1 else ", ".join(on[:-1]) + " and " + on[-1]
    size_of = lambda n: _shape(w.shapes[n])
    every = sorted({e["i"]: e for l in layers.values() for e in l}.values(), key=lambda e: e["i"])
    mods = [(e["path"], e["m"]) for e in every]
    latent = any("kv_a" in p for p, _ in mods)
    rows = []
    for spot, (key, on) in enumerate(plan):
        steps = {l: picked[key][l] for l in on} if key != "qkv" else {}
        flat = sorted({e["i"]: e for l in steps.values() for e in l}.values(), key=lambda e: e["i"])
        if key == "qkv":
            if reuse is not None:
                box = _box("q only", ", ".join(_last(p) for p, _ in mods if _io(_)), f"{_arrow(layers['Q'][-1]['m'])}, only Q", mods)
            elif len(mods) == 1:
                box = _box("fused", f"{_last(mods[0][0])}, fused", f"{_arrow(mods[0][1])}, then split", mods)
            elif len(mods) == 3 and all(len(l) == 1 for l in layers.values()):
                box = _box("separate", ", ".join(_last(p) for p, _ in mods),
                           f"{_io(mods[0][1])[0]} → " + ", ".join(str(_io(m)[1]) for _, m in mods), mods)
            else:
                text = lambda l: "\n".join(_last(e["path"]) + (" " + _arrow(e["m"]) if _io(e["m"]) else "") for e in l)
                box = _box("other", "Q, K, V layers", text(every), mods)
            outs = {l: layers[l][-1]["outs"][0] for l in "QKV" if layers[l]}
            box["out"] = size_of(outs["Q"]) if len(set(outs.values())) == 1 else ", ".join(f"{l} {size_of(n)}" for l, n in outs.items())
        elif key == "heads":
            kind = "MLA" if latent else "MHA" if kv == heads else "MQA" if kv == 1 else "GQA"
            note = {"MLA": "K, V made from a compressed vector", "MHA": "each head has its own K, V",
                    "MQA": "all share 1 K, V head (MQA)", "GQA": f"only {kv} K, V heads (GQA)"}[kind]
            word = "heads" if kind in ("MHA", "MLA") else "Q heads"
            box = _box(kind, f"Split: {heads} {word} × {d}" if "Q" in on else f"Split {say(on)} into heads", note)
            if ("K" in on or reuse is not None) and heads > 1 and heads % kv == 0:
                box["split"] = _groups(heads, kv)
            box["info"] = _ran(path, flat)
        elif key == "qknorm":
            split = any(k2 == "heads" for k2, _ in plan[:spot])
            box = _box("qknorm" + str(split), f"{_norm_name(flat[0]['m'])} on {say(on)}",
                       "inside each head" if split else "before the split into heads", [(e["path"], e["m"]) for e in flat])
        elif key == "rope":
            box = _box("RoPE" + say(on), f"RoPE rotates {say(on)}", "this is where position enters")
            box["info"] = _ran(path, flat)
        elif key == "repeat":
            box = _box("repeat", f"Copy {say(on)} heads", f"{kv} → {heads}, so every Q head has a partner")
            box["info"] = _ran(path, flat)
        else:
            box = _box(key, _last(flat[0]["path"]), type(flat[0]["m"]).__name__, [(e["path"], e["m"]) for e in flat])
        if key == "repeat":
            box["out"] = f"{heads} × {t} × {d}"
        elif steps:
            lasts = {l: _shape(w.shapes[es[-1]["outs"][0]]) for l, es in steps.items()}
            box["out"] = next(iter(lasts.values())) if len(set(lasts.values())) == 1 else ", ".join(f"{l} {v}" for l, v in lasts.items())
        rows.append({"k": key, "d": box})

    if reuse is not None:           # they arrive before anything is done to them
        box = _box("reuse", f"K, V reused from block {reuse}", "this block makes none of its own")
        box["note"] = f"Block {reuse} already prepared them, so this block needs less memory and less work."
        rows.insert(next((i for i, r in enumerate(rows) if r["k"] == "repeat"), len(rows)), {"k": "reuse", "d": box})
    if extra:
        if odd:                 # learned numbers that are part of it, so that they are counted here
            alone = {id(p): (f"{path}.{n}", p) for n, p in attn.named_parameters(recurse=False)}
            for e in w.before(soft["outs"][0]) + w.events:
                if e["i"] < soft["i"] and e["m"] is None:
                    for n, p in [alone.pop(id(w.keep[i])) for i in e["ins"] if id(w.keep[i]) in alone]:
                        extra["info"].append({"path": n, "cls": "weight", "shape": " × ".join(map(_n, p.shape)), "n": _numel(p)})
        rows.append({"k": "extra", "d": extra})
    root = _with_earlier(w, q, root)
    score_text = "QKᵀ" + (f" ÷ √{root}" if root != 1 else "") + (" + extra" if extra else "") + (" + ALiBi" if alibi else " + distance table" if table else "") + (", masked" if masked else "")
    core_box = _box("softmax" + ("+alibi" if alibi else "+table" if table else ""), "Attention in each head", f"softmax({score_text}) × V")
    core_box["info"] = _ran(path, inner)
    core_box["out"] = _shape(w.shapes[out_node])
    if kv < heads and "repeat" not in picked:
        core_box["note"] = f"The {kv} K, V heads are shared inside this step. They are not copied first."
    for e in [e for e in ev if _is_distances(e["path"], e["m"])] if table else []:
        rows.append({"k": "distance", "d": _distance_box(e["path"], e["m"]) | {"out": _shape(w.shapes[e["outs"][0]])}})
    rows.append({"k": "core", "d": core_box})

    plus = False
    down = w.after(out_node)
    for e in w.before(result):
        if e["i"] not in down:
            continue
        x_in = [i for i in e["ins"] if "x" in w.tags[i]]
        if e["m"] is not None:
            if re.search(r"dropout|identity", e["name"].lower()):
                continue
            if _io(e["m"]):
                rows.append({"k": "out", "d": _box("out", _last(e["path"]), _arrow(e["m"]) + (", joins the heads" if isinstance(e["m"], _Weight) and heads > 1 else ""), [(e["path"], e["m"])]) | {"out": _shape(w.shapes[e["outs"][0]])}, "at": e["i"]})
            else:
                name = _norm_name(e["m"]) if _is_norm(e["m"]) else _last(e["path"])
                rows.append({"k": "after:" + name, "d": _box("after:" + name, name, _last(e["path"]), [(e["path"], e["m"])]), "at": e["i"]})
        elif any("residual" in w.tags[i] and "x" not in w.tags[i] for i in e["ins"]):
            plus = True
        elif odd and 0 in e["ins"] and re.fullmatch(_ADD, _bare(e["name"])):
            rows.append({"k": "back", "d": {"op": "+", "kind": "+", "sub": "add to token", "out": _shape(w.shapes[e["outs"][0]])}, "at": e["i"]})
        elif x_in and w.shapes[e["outs"][0]][-1] == heads * d and w.shapes[x_in[0]][-1] == d and heads > 1:
            box = _box("join", "Join the heads", f"{heads} × {d} → {heads * d}")
            box["info"] = _ran(path, [e])
            box["out"] = _shape(w.shapes[e["outs"][0]])
            rows.append({"k": "join", "d": box, "at": e["i"]})
    kind = "MLA" if latent else "MHA" if kv == heads else "MQA" if kv == 1 else "GQA"
    title = {"MHA": "Attention, one K, V per head"}.get(kind, f"Attention, {kind}")
    rows.insert(0, {"k": "label", "d": {"label": title, "kind": title + (", reuse" if reuse is not None else "")}})
    return {"rows": rows, "plus": plus, "reuse": reuse, "proof": proof, "extra": bool(extra), "heads": heads, "kv": kv, "head_dim": d, "v_dim": w.shapes[v][-1],
            "pos": "RoPE" if "rope" in picked else "ALiBi" if alibi else "distance table" if table else None} | ({"nth": nth} if odd else {})


def _read_moe(path, calls, cfg):
    n, top, size = ("?" if x is None else x for x in _experts(cfg))
    rows, seen = [], set()
    for p, m in calls:
        part = p[len(path) + 1:].split(".")[0]
        if part in seen:
            continue
        seen.add(part)
        if "shared" in part:
            if "gate" in part:
                continue
            rows.append({"k": "shared", "d": _box("shared", _last(part), "an MLP every token uses", [(f"{path}.{part}", m)])})
        elif "expert" in part:
            rows.append({"k": "experts", "d": _box("experts", f"{n} experts, inner size {size}", "each a small MLP, results added up", [(f"{path}.{part}", m)])})
        elif re.search(r"gate|router", part):
            rows.append({"k": "router", "d": _box("router", "Router", f"{part}, picks {top} of {n} experts per token", [(p, m)])})
    if not any(r["k"] == "experts" for r in rows):          # experts that are kept in one stack of weights, as in JetMoe
        stacks = [(p, m) for p, m in calls if "expert" in type(m).__name__.lower()]
        gates = [(p, m) for p, m in calls if _io(m)][:1]
        rows += [] if any(r["k"] == "router" for r in rows) else [{"k": "router", "d": _box("router", "Router", f"{_last(p)}, picks {top} of {n} experts per token", [(p, m)])} for p, m in gates]
        rows.append({"k": "experts", "d": _box("experts", f"{n} experts, inner size {size}", "each a small MLP, results added up", stacks)})
    rows.insert(0, {"k": "label", "d": {"label": "Mixture of experts", "kind": "moe"}})
    return {"rows": rows, "plus": False, "width": size}


def _inner_size(events, shapes):
    """How wide the MLP is where it bends. The layers around it can be small ones that were added, as in LoRA. None if it is split in two."""
    if any(e["name"].strip("_") in ("chunk", "split", "tensor_split") for e in events if e["m"] is None):
        return None
    acts = [e for e in events if (_is_act(e["m"]) if e["m"] is not None else re.search(ACTS, _bare(e["name"])))]
    return shapes[acts[-1]["outs"][0]][-1] if acts else None


def _read_mlp(w, path, mlp, result):
    chain = [e for e in w.before(result)]
    lin = [e for e in chain if e["m"] is not None and _io(e["m"])]
    if len(lin) < 2:
        return None
    down, ups = lin[-1], lin[:-1]
    is_act = lambda e: _is_act(e["m"]) if e["m"] is not None else bool(re.search(ACTS, e["name"]))
    acts = [e for e in chain if is_act(e)]
    big = lambda i: "x" in w.tags[i] and len(w.shapes[i]) >= 2
    muls = [e for e in chain if e["m"] is None and e["name"].strip("_") in ("mul", "multiply", "imul", "rmul")
            and len(e["ins"]) == 2 and all(big(i) for i in e["ins"])]
    act = _act_name(acts[0]["name"]) if acts else None
    width = _inner_size(chain, w.shapes) or _io(down["m"])[0]
    mod = lambda e: [(e["path"], e["m"])] if e["m"] is not None else []
    size = lambda e: {"out": _shape(w.shapes[e["outs"][0]])}
    rows, plus = [], False

    def act_box(kind, e, sub):
        box = _box(kind, _act_name(e["name"]), sub, mod(e))
        box["info"] = box["info"] or _ran(path, [e])
        return box | size(e)

    gated = len(muls) == 1 and len(ups) in (1, 2)
    if gated:
        sides = [{e["i"] for e in w.before(n)} | {-1} for n in muls[0]["ins"]]
        gate = next((s for s in (0, 1) if any(a["i"] in sides[s] for a in acts)), 0)
        near = [a for a in acts if a["i"] in sides[gate]]
        act = _act_name(near[-1]["name"]) if near else act          # Gemma 3n first drops small values with a ReLU
        label = f"MLP with { {'SiLU': 'SwiGLU', 'GELU': 'GeGLU', 'ReLU': 'ReGLU', None: 'bilinear gate'}.get(act, act + ' gate')}, gated"
    else:
        label = f"MLP with {act}" if act else "MLP, no activation"
    done, cut, now = set(), None, -1
    if gated and len(ups) == 1:
        cut = next((e for e in chain if e["name"].strip("_") in ("chunk", "split", "tensor_split") and len(e["outs"]) == 2), None)
    for e in chain:
        for r in rows:
            r.setdefault("at", now)
        now = e["i"]
        if e is cut:
            first = cut["outs"][0] in muls[0]["ins"] or not acts or cut["outs"][0] not in acts[0]["ins"]
            names = ["1st half", "2nd half"][::-1 if first else 1]
            box = lambda title, use: _box("halves", title, f"{use}, {_n(width)}") | {
                "out": _shape(w.shapes[cut["outs"][0]]), "info": _ran(path, [cut])}
            rows.append({"k": "halves", "d": {"kind": "halves", "pair": [box(names[0], "gate"), box(names[1], "up")]}})
        elif e in ups:
            if gated and len(ups) == 2:
                if "up" in done:
                    continue
                done.add("up")
                pair = sorted(ups, key=lambda u: u["i"] not in sides[gate])
                box = {"kind": "gated", "pair": [_box("gated", _last(u["path"]), _arrow(u["m"]), mod(u)) | size(u) for u in pair]}
                rows.append({"k": "in", "d": box})
            elif gated:
                rows.append({"k": "in", "d": _box("fused gate", _last(e["path"]), f"{_arrow(e['m'])}, gate and up in one", mod(e)) | size(e)})
            else:
                key = "in" if len(ups) == 1 else "x:" + _last(e["path"])
                rows.append({"k": key, "d": _box("plain", _last(e["path"]), _arrow(e["m"]), mod(e)) | size(e)})
        elif e in acts:
            if gated and e["i"] < muls[0]["i"]:
                rows.append({"k": "act", "d": {"kind": "gated", "pair": [act_box("gated", e, "the gate"), None]}})
            else:
                rows.append({"k": "act", "d": act_box("plain", e, "bends the values")})
        elif gated and e is muls[0]:
            rows.append({"k": "mul", "d": {"op": "×", "sub": "gate × up", "kind": "gated"} | size(e)})
        elif e is down:
            rows.append({"k": "out", "d": _box("down", _last(e["path"]), _arrow(e["m"]), mod(e)) | size(e)})
        elif e["m"] is not None and _is_norm(e["m"]):
            rows.append({"k": "norm", "d": _box("innernorm", _norm_name(e["m"]), _last(e["path"]), mod(e))})
        elif e["m"] is None and any("residual" in w.tags[i] and "x" not in w.tags[i] for i in e["ins"]):
            plus = True
        elif e["m"] is None and e["i"] > down["i"] and 0 in e["ins"] and re.fullmatch(_ADD, _bare(e["name"])):
            rows.append({"k": "back", "d": {"op": "+", "kind": "+", "sub": "add to token"} | size(e)})
    for r in rows:
        r.setdefault("at", now)
    rows.insert(0, {"k": "label", "d": {"label": label, "kind": label}})
    return {"rows": rows, "plus": plus, "width": width}


# ---------------------------------------------------------------- running the model once
def _experts(cfg):
    """(number of experts, how many run for each token, their inner size), None where the settings do not say."""
    look = lambda *names: _cfg(cfg, *names, default=_cfg(getattr(cfg, "ffn_config", None), *names))
    return (look("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"),
            look("num_experts_per_tok", "moe_top_k", "num_experts_per_token"),
            look("moe_intermediate_size", "intermediate_size", "ffn_hidden_size"))


def _hint(name, m):
    """What the names say. Only a hint: what a part does decides, see _roles."""
    name = _last(name)
    attn, mlp = r"attn|attention|mixer|mamba|ssm|recurrent|temporal|conv", r"mlp|ffn|feed_?forward|moe|ff\b"
    # the name in the block says more than the class: GptOssMLP has "ssm" in it, RecurrentGemmaMlp "recurrent"
    for text, order in ((name.lower(), (("attn", attn), ("mlp", mlp))), (type(m).__name__.lower(), (("mlp", mlp), ("attn", attn)))):
        for role, words in order:
            if re.search(words, text):
                return role
    return None


_idle = lambda m: bool(re.search(r"dropout|identity|droppath", type(m).__name__.lower()))
_plain = lambda m: _is_norm(m) or _idle(m) or _is_act(m) or bool(_io(m))        # one simple layer, nothing to look into
_bare = lambda name: name.strip("_")
_ADD, _MUL = r"i?add|radd|i?sub|rsub", r"i?mul|rmul|multiply|i?truediv|div|divide|true_divide"
# these only move, cut or convert numbers
_MOVES = (r"(re)?view|reshape|(un)?flatten|transpose|swapaxes|permute|movedim|t|contiguous|to|type|type_as|float|half|double|bfloat16|clone|detach|"
          r"get|getitem|setitem|unsqueeze|squeeze|expand|expand_as|broadcast_to|chunk|split|tensor_split|unbind|select|narrow|dropout|copy|"
          r"index_select|cpu|cuda|requires_grad|data|view_as|reshape_as")


def _mixes_tokens(m, args, kwargs, x):
    """Run the part again with another first token. If other tokens come out different, the part looks across tokens."""
    try:
        text = x.shape.index(1) + 1 if x.dim() > 3 else x.dim() - 2      # the axis after the batch of one
        y = x.clone()
        y.select(text, 0).add_(1 + y.select(text, 0).abs().mean())
        swap = lambda v: y if v is x else v
        with torch.no_grad():
            a, b = (_tensor(m(*[f(v) for v in args], **{k: f(v) for k, v in kwargs.items()})) for f in (lambda v: v, swap))
        text = a.shape.index(1) + 1 if a.dim() > 3 else a.dim() - 2
        a, b = (v.narrow(text, 1, v.shape[text] - 1).float().nan_to_num() for v in (a, b))
        return bool((a - b).abs().max() > 1e-6 * a.abs().max())
    except Exception:
        return None


def _steps(events, tags, shapes):
    """A part in a few words, in the order it runs: its layers with their sizes, and the arithmetic between them."""
    out = []
    for e in events:
        m, name = e["m"], _bare(e["name"])
        if m is not None:
            if _idle(m):
                continue
            text = _arrow(m) if _io(m) else _norm_name(m) if _is_norm(m) else _act_name(type(m).__name__) if _is_act(m) else type(m).__name__
        elif re.search(ACTS, name):
            text = _act_name(name)
        elif re.fullmatch(_MOVES, name):
            continue
        else:
            text = "+" if re.fullmatch(_ADD, name) else "×" if re.fullmatch(_MUL, name) else name.replace("_", " ")
        if not out or out[-1] != text:
            out.append(text)
    return ", ".join(out[:7]) + (", …" if len(out) > 7 else "")


def _trace(model, blocks_name, blocks, cfg, tick):
    """Run 4 tokens. Every block is followed from its input to its output, and every part of it is looked into."""
    outside, flows, ends, times, handles = [], [None] * len(blocks), {}, [0] * len(blocks), []
    where, holders, trails, differs = {}, set(), {}, set()

    def whose(child):
        """(path in the block, method) of the code that runs right now; child is the layer it is calling."""
        f, found = sys._getframe(2), None
        while f is not None:
            if "self" in f.f_code.co_varnames[:1]:
                me = f.f_locals.get("self")
                if isinstance(me, nn.Module) and me is not child:
                    if found is None:
                        found = me, f.f_code.co_name
                    elif me is found[0] and f.f_code.co_name not in ("__call__", "_call_impl", "_wrapped_call_impl"):
                        found = me, f.f_code.co_name
                    elif me is not found[0]:
                        break
            f = f.f_back
        return (where.get(id(found[0]), ""), found[1]) if found else ("", "")

    watch, outer, whole = _Watch(), _Watch(whose), _Watch(lambda child: ("", ""))
    watch.learned = any(_is_distances(n, m) for n, m in model.named_modules())
    pre = lambda m, f: handles.append(m.register_forward_pre_hook(f, with_kwargs=True))
    hook = lambda m, f: handles.append(m.register_forward_hook(f, with_kwargs=True))
    first = lambda a, k: a[0] if a else k.get("hidden_states")

    for name, m in model.named_modules():
        if name == blocks_name or name.startswith(blocks_name + "."):
            continue
        if not list(m.children()) or _is_norm(m) or list(m.parameters(recurse=False)):
            hook(m, lambda m, a, k, o, name=name: outside.append((name, m, _tensor(o).shape if _tensor(o) is not None else ())))
    pre(blocks[0], lambda m, a, k: outside.append(("__blocks__", None, ())))

    def look_into(path, m, args, kwargs, out):
        """Read a part in every way that fits. Which one counts is decided when the whole block is known."""
        watch.on = False
        got = {"m": m, "attn": None, "mlp": None, "moe": any("expert" in p[len(path):] + type(x).__name__.lower() for p, x in watch.calls)}
        try:
            result = watch.node(_tensor(out))
        except Exception:
            result = None
        for role, read in (("attn", lambda: _read_attention(watch, path, m, result)),
                           ("mlp", lambda: _read_moe(path, watch.calls, cfg) if got["moe"] else _read_mlp(watch, path, m, result))):
            if role == "mlp" and got["attn"]:
                continue
            try:
                got[role] = read()
            except Exception:       # not built like that
                pass
            if role == "attn" and not got["attn"] and any(e["name"].lower() == "softmax" for e in watch.events):
                before = [dict(e) for e in watch.events]
                try:
                    got["attn"] = _read_odd_attention(watch, path, m, result)
                except Exception:
                    pass
                if not got["attn"]:
                    watch.events = before
            if got[role] and result is not None and not (role == "mlp" and got["moe"]):
                kept = list(got[role]["rows"])
                try:
                    _draw_side_paths(watch, got[role], result)
                except Exception:       # then the check says that something is not drawn
                    got[role]["rows"] = kept
                for r in got[role]["rows"]:
                    r.pop("at", None)
        inner = watch.before(result) if result is not None else []
        got["steps"] = _steps(inner or watch.events, watch.tags, watch.shapes)
        got["ran"] = [(p, x) for p, x in dict((p, x) for p, x in watch.layers() if not isinstance(x, str)).items()]
        got["list"] = _generic(path, watch.layers(), type(m).__name__)
        got["soft"] = any(e["name"].lower() in ("softmax", "scaled_dot_product_attention") for e in watch.events)
        got["again"] = (args, kwargs, _tensor(first(args, kwargs)))
        watch.ids = watch.keep = watch.events = watch.shared = watch.owner = None
        return got

    def start(i, b, a, k):
        outer.start(b, a, k, f"{blocks_name}.{i}", i)
        outer.parts, outer.top = {}, None

    # a layer can belong to several blocks, such as one activation for all: only the block that runs now counts
    def enter(i, name, m, a, k, simple):
        if not outer.on or i != outer.block:
            return
        outer.enter(name, m, a, k)
        if outer.depth == 1:
            outer.top = name
            if not _plain(m):
                watch.start(m, a, k, f"{blocks_name}.{i}.{name}", i)
        elif simple:
            watch.enter(f"{blocks_name}.{i}.{name}", m, a, k)

    def leave(i, name, m, a, k, o, simple):
        if not outer.on or i != outer.block:
            return
        if outer.depth > 1:
            if simple:
                watch.leave(f"{blocks_name}.{i}.{name}", m, o)
        elif watch.on:
            outer.parts[name] = look_into(f"{blocks_name}.{i}.{name}", m, a, k, o)
        outer.leave(name, m, o)

    def finish(i, b, a, k, o):
        times[i] += 1
        trail = [e["name"] for e in outer.events] if outer.on else None
        if times[i] > 1 and trail != trails.get(i):
            differs.add(i)
        trails[i] = trail
        ends[i] = (_copy(first(a, k)), _copy(o), _tensor(first(a, k)))
        if outer.on:
            outer.on = False
            out = _tensor(o)
            end = outer.ids.get(id(out)) if out is not None else None
            chain = outer.before(end) if end is not None else []
            for e in chain:         # a factor of exactly 1 changes nothing
                if e["m"] is None and re.fullmatch(_MUL, _bare(e["name"])):
                    one = next((n for n in e["ins"] if "x" in outer.tags[n]), None)
                    x, y = (outer.keep[one] if one is not None else None), outer.keep[e["outs"][0]]
                    e["idle"] = x is not None and x.shape == y.shape and bool(torch.equal(x, y))
            flows[i] = {"events": outer.events, "chain": chain, "tags": outer.tags, "shapes": outer.shapes, "maker": outer.maker,
                        "parts": outer.parts, "holders": holders, "end": end, "start": outer.ids.get(id(_tensor(first(a, k)))),
                        "used": outer.weights(chain)}
            outer.ids = outer.keep = outer.shared = None
        tick(1)

    for i, b in enumerate(blocks):
        pre(b, lambda m, a, k, i=i: start(i, m, a, k))
        where[id(b)] = ""
        open_up = set()
        for name, m in b.named_children():          # a wrapper that holds the norms and the attention together, as in DBRX
            if "norm" in type(m).__name__.lower() and any(_hint(n, x) == "attn" for n, x in m.named_children()):
                open_up.add(name)
        # BERT and its relatives keep the way up of the MLP in one part and the way down, the + and the norm in another
        halves = [getattr(b, x, None) for x in ("intermediate", "output")]
        if all(isinstance(m, nn.Module) and any(_io(x) for x in m.children()) and not isinstance(getattr(b, "mlp", None), nn.Module) for m in halves):
            open_up |= {"intermediate", "output"}
        for name, m in b.named_children():          # T5 has a list of small parts: each is a norm, the attention or the MLP, and the +
            if isinstance(m, nn.ModuleList) and len(list(b.children())) == 1:
                open_up |= {f"{name}.{n}" for n, x in m.named_children() if any(_is_norm(y) for y in x.children())}
        for name, m in b.named_modules():
            if not name:
                continue
            where[id(m)] = name
            if name in open_up or isinstance(m, (nn.ModuleList, nn.ModuleDict)):
                holders.add(name)
                continue
            simple = not list(m.children()) or bool(_io(m)) or _is_norm(m)
            pre(m, lambda m, a, k, i=i, name=name, simple=simple: enter(i, name, m, a, k, simple))
            hook(m, lambda m, a, k, o, i=i, name=name, simple=simple: leave(i, name, m, a, k, o, simple))
        hook(b, lambda m, a, k, o, i=i: finish(i, m, a, k, o))
        pre(b, lambda m, a, k, i=i: whole.enter(f"{blocks_name}.{i}", m, a, k))
        hook(b, lambda m, a, k, o, i=i: whole.leave(f"{blocks_name}.{i}", m, o))
    for name, m in model.named_modules():
        if name and not (name + ".").startswith(blocks_name + ".") and not (blocks_name + ".").startswith(name + "."):
            pre(m, lambda m, a, k, name=name: whole.enter(name, m, a, k))
            hook(m, lambda m, a, k, o, name=name: whole.leave(name, m, o))

    was_training = [m for m in model.modules() if m.training]
    try:
        model.eval()
        table = model.get_input_embeddings().weight
        ids = torch.tensor([[11, 25, 7, 42]], device=table.device) % table.shape[0]
        with torch.no_grad(), whole, outer, watch:
            whole.start(model, (ids,), {}, "")
            # transformers 4 hands K and V to later blocks through the cache only
            got = _run(model, ids, any(getattr(m, "is_kv_shared_layer", False) is True for m in blocks.modules()))
            whole.on = False
        outside = _way_outside(whole, outside, got, blocks_name)
        error = None
    except Exception as e:
        error = e
    finally:
        for h in handles:
            h.remove()
    if error is None:
        known = {}
        for flow in flows:
            for name, p in (flow or {"parts": {}})["parts"].items():
                key = type(p["m"]), _last(name)
                if not p["attn"] and key not in known:
                    known[key] = _mixes_tokens(p["m"], *p["again"])
                p["mixes"] = True if p["attn"] else known[key]
                del p["again"]
    for m in was_training:
        m.training = True
    return outside, flows, ends, [-n if i in differs else n for i, n in enumerate(times)], error


def _way_outside(w, outside, got, blocks_name):
    """The layers before and after the blocks, with the arithmetic between them put where it happens."""
    logits = getattr(got, "logits", None)
    end = w.ids.get(id(logits)) if logits is not None else None
    if end is None:
        return outside
    chain, out, todo, held = w.before(end), [], list(outside), []

    def flush():
        if held:
            out.append(("__steps__", _steps(held, w.tags, w.shapes), w.shapes[held[-1]["outs"][0]]))
            held.clear()
    made = {n: e["path"] for e in w.events if e["m"] is not None for n in e["outs"]}
    for e in chain:
        # what a step reads was made before it, such as the position table that is added to the tokens
        ready = max((k for k, x in enumerate(todo) for n in e["ins"] if x[0] == made.get(n) and x[0] != "__blocks__" and "x" not in w.tags[n]), default=None)
        if ready is not None and "__blocks__" not in [x[0] for x in todo[:ready]]:
            flush()
            out += todo[:ready + 1]
            del todo[:ready + 1]
        if e["m"] is None:
            if re.fullmatch(_MUL, _bare(e["name"])):
                x = next((w.keep[n] for n in e["ins"] if "x" in w.tags[n]), None)
                y = w.keep[e["outs"][0]]
                if x is not None and x.shape == y.shape and torch.equal(x, y):
                    continue
            if w.keep[e["outs"][0]].is_floating_point() and _steps([e], w.tags, w.shapes):
                held.append(e)
            continue
        flush()
        inside = e["path"].startswith(blocks_name + ".")
        spot = next((n for n, x in enumerate(todo) if x[0] == ("__blocks__" if inside else e["path"]) or not inside and x[0].startswith(e["path"] + ".")), None)
        if spot is not None:
            while spot + 1 < len(todo) and not inside and todo[spot + 1][0].startswith(e["path"] + "."):
                spot += 1
            out += todo[:spot + 1]
            del todo[:spot + 1]
    flush()
    return out + todo


def _roles(parts, helpers=()):
    """What every part of a block does. Attention is what weighs tokens against each other, whatever it is called.

    helpers are parts that hand several results to the block, such as hyper-connections: they steer, they are not the MLP.
    """
    roles = {n: "attn" for n, p in parts.items() if p["attn"]}
    parts = {n: p for n, p in parts.items() if n not in helpers}
    for n, p in parts.items():
        if n not in roles and not p["mixes"] and (_hint(n, p["m"]) == "mlp" or p["moe"] and p["mlp"]):
            roles[n] = "mlp"
    good = [n for n, r in roles.items() if r == "mlp" and parts[n]["mlp"]]
    if good:                                    # named like an MLP, but not built like one, next to a real one
        roles = {n: r for n, r in roles.items() if r != "mlp" or n in good}
    if "attn" not in roles.values():            # Mamba and the like take the place of attention
        across = [n for n, p in parts.items() if n not in roles and (p["mixes"] or p["mixes"] is None and _hint(n, p["m"]) == "attn")]
        roles.update({n: "attn" for n in [n for n in across if parts[n]["soft"]] or across})
    if "mlp" not in roles.values():
        bends = [n for n, p in parts.items() if n not in roles and p["mlp"] and not (p["mixes"] and "attn" in roles.values()) and not p["mlp"]["rows"][0]["d"]["label"].endswith("no activation")]
        roles.update({n: "mlp" for n in bends[-1:]})
    return roles


def _block(path, block, flow):
    """One block as (rows, facts, what each part does, doubts). Everything between its input and its output gets a row."""
    if not flow or not flow["chain"]:
        return [], {}, {}, ["its steps could not be followed from input to output"], []
    parts, tags, shapes, maker = flow["parts"], flow["tags"], flow["shapes"], flow["maker"]
    needed = {n for e in flow["chain"] for n in e["ins"]} | {flow["end"]}
    helpers = {e["path"] for e in flow["chain"] if e["m"] is not None and len(needed & set(e["outs"])) > 1}
    roles, doubts, remarks = _roles(parts, helpers), [], []
    hangs = lambda e: [n for n in e["ins"] if "x" in tags[n]]

    # 1. sort the events: what is it, and whose code ran it
    def owner(e):
        name, method = e.get("owner") or ("", "")
        while name and name in flow["holders"]:
            name = name.rpartition(".")[0]
        return name, method

    items = []              # [kind, name, events]
    for e in flow["chain"]:
        m, op, (own, method) = e["m"], _bare(e["name"]), owner(e)
        if m is not None and _idle(m) or m is None and re.fullmatch(_MOVES, op) or e.get("idle"):
            continue
        if own and not (m is not None and e["path"] in roles):
            kind, name = "part", f"{own}.{method}" if method != "forward" else own
        elif m is None:
            kind = "loose" if re.search(ACTS, op) else "+" if re.fullmatch(_ADD, op) and len(set(hangs(e))) > 1 else "scale" if (
                re.fullmatch(_MUL, op) and all("x" in tags[n] or math.prod(shapes[n]) <= max(shapes[e["outs"][0]][-1], 1) for n in e["ins"])
                and len(set(hangs(e))) == 1) else "math"
            name = op
        else:
            name = e["path"]
            kind = "norm" if _is_norm(m) else roles.get(name) or ("part" if name in parts else "loose")
        if items and (kind in ("math", "+", "scale") and items[-1][0] == kind or kind == "part" and items[-1][:2] == [kind, name] or
                      items[-1][0] == "loose" and (kind == "loose" or kind == "math" and re.fullmatch(_MUL, op))):
            items[-1][2].append(e)
        else:
            items.append([kind, name, [e]])
    # loose layers are the MLP when the block has no other
    if "mlp" not in roles.values():
        spots = [it for it in items if it[0] == "loose" and sum(1 for e in it[2] if e["m"] is not None and _io(e["m"])) > 1]
        for it in spots[-1:]:
            it[0] = "loose mlp"
            roles.update({e["path"]: "mlp" for e in it[2] if e["m"] is not None})
    # a factor belongs to the + right before or after it
    def next_to(e, wanted):
        todo, seen = hangs(e), set()
        while todo:
            x = todo.pop()
            up = maker[x]
            if up is None or up in seen:
                continue
            seen.add(up)
            if up in wanted:
                return up
            up = flow["events"][up]
            if up["m"] is None and re.fullmatch(_MOVES, _bare(up["name"])):
                todo += hangs(up)
    pluses = {e["i"]: it for it in items if it[0] == "+" for e in it[2]}
    factors = {e["i"]: it for it in items if it[0] == "scale" for e in it[2]}
    for i, it in pluses.items():
        near = next_to(flow["events"][i], factors)
        if near is not None:
            it[1] = "scaled"
            factors[near][1] = "used"
    for i, it in factors.items():
        near = next_to(flow["events"][i], pluses)
        if near is not None:
            pluses[near][1], it[1] = "scaled", "used"
    items = [it for it in items if it[:2] != ["scale", "used"]]

    # 2. who reads whom
    at = {e["i"]: n for n, it in enumerate(items) for e in it[2]}

    def sources(n):
        """The rows that feed row n; -1 is the block's own input."""
        found, seen, todo = set(), set(), [x for e in items[n][2] for x in hangs(e)]
        while todo:
            x = todo.pop()
            if x in seen:
                continue
            seen.add(x)
            e = maker[x]
            if e is None:
                found.add(-1)
            elif e in at:
                if at[e] != n:
                    found.add(at[e])
            else:
                todo += hangs(flow["events"][e])
        return found
    feeds = [sources(n) for n in range(len(items))]

    def above(n):
        got, todo = set(), [n]
        while todo:
            for k in feeds[todo.pop()] - got:
                got.add(k)
                if k >= 0:
                    todo.append(k)
        return got
    kinds = [it[0] for it in items]
    a = next((n for n, k in enumerate(kinds) if k == "attn"), None)
    b = next((n for n, k in enumerate(kinds) if k in ("mlp", "loose mlp")), None)
    parallel = a is not None and b is not None and a not in above(b) and b not in above(a)
    size = _shape(shapes[flow["end"]])
    plus = lambda name="": {"op": "+", "kind": "+", "out": size,
                            "sub": "add both to token" if parallel else "add to token, scaled" if name == "scaled" else "add to token"}

    def called(n):
        if n < 0:
            return "the block's input"
        kind, name, ev = items[n]
        if kind == "+":
            k = next((k for k in range(n - 1, -1, -1) if items[k][0] != "+"), None)
            return "the + after " + called(k) if k is not None else "the first +"
        if kind in ("math", "scale"):
            return "the arithmetic" if n == 0 else "the arithmetic after " + called(n - 1)
        if kind == "part" and name not in parts and "." in name and not any(x["path"] == name for x in ev):
            return ": ".join(name.rsplit(".", 1))
        return _last(name) if kind != "loose mlp" else _last(ev[0]["path"] or name)

    # 3. the rows
    rows, facts = [], {}
    done = lambda: {x["k"] for x in rows}
    add_key = lambda: "add2" if {"mlp", "attn"} <= done() else "add1"
    for n, (kind, name, ev) in enumerate(items):
        e = ev[0]
        out = {"out": _shape(shapes[ev[-1]["outs"][0]])}
        if kind == "+":
            if not (rows and rows[-1].get("built_in")):
                rows.append({"k": add_key(), "d": plus(name)})
        elif kind == "norm":
            if b is not None and n > b:
                key = "n5" if "add2" in done() else "n4"
            elif a is not None and n > a:
                key = "n3" if "add1" in done() or parallel or n + 1 == b and "+" not in kinds else "n2"
            else:
                key = "n1"
            rows.append({"k": key, "d": _box(_norm_name(e["m"]), _norm_name(e["m"]), name, [(f"{path}.{name}", e["m"])]) | out})
        elif kind in ("attn", "mlp", "loose mlp"):
            role = kind.split()[-1]
            if kind == "loose mlp":
                calls = [(f"{path}.{x['path']}", x["m"]) if x["m"] is not None else (f"{path}: {x['name']}", x["name"]) for x in ev]
                calls = [c for c in calls if not isinstance(c[1], str) or re.search(ACTS, c[1])]
                act = next((_act_name(m if isinstance(m, str) else type(m).__name__) for _, m in calls if isinstance(m, str) or _is_act(m)), None)
                part = {"rows": _generic(path, calls, f"MLP with {act}" if act else "MLP"), "plus": False}
                lin = [m for _, m in calls if _io(m)]
                if act and len(lin) == 2 and len(calls) == 3:       # the plain up, bend, down pattern
                    for row, key, look in zip(part["rows"][1:], ("in", "act", "out"), ("plain", "plain", "down")):
                        row["k"], row["d"]["kind"] = key, look
                part["width"] = _io(lin[0])[1] if lin else None
                part["width"] = _inner_size(ev, shapes) or part["width"]
            else:
                p = parts[name]
                part = p[role] or {"rows": p["list"], "plus": False}
                if p[role]:
                    drawn = _drawn(part["rows"])
                    own = lambda x, m: [f"{x}.{n}" for n, _ in m.named_parameters(recurse=False)] if list(m.children()) else []
                    missed = [x for x, m in p["ran"] if _count(m) and not any(x == y or x.startswith(y + ".") for y in drawn)
                              and not (own(x, m) and set(own(x, m)) <= set(drawn))
                              and not (role == "mlp" and p["moe"])]
                    if missed:
                        doubts.append(f"{', '.join(_last(x) for x in missed)} inside {name} is not drawn")
                    if part.get("proof") is False:
                        doubts.append(f"working out {name} again from its Q, K and V gives another result, so it does more than is drawn")
                elif role == "attn" and not p["soft"]:
                    remarks.append(f"{type(p['m']).__name__} mixes the tokens without attention scores. Its layers are listed in the order they ran")
                else:
                    doubts.append(f"{type(p['m']).__name__} is built in a way that layersmith does not know, so its layers are only listed")
            x = next((k for k in hangs(e)), None)
            if x is not None and part["rows"]:
                width = shapes[x][-1]
                box = _box("input", "Input", f"tokens × {_n(width)}") | {"out": _shape(shapes[x])}
                box["note"] = f"Each token comes in as {_n(width)} numbers."
                part["rows"].insert(1, {"k": "input", "d": box})
            if role == "mlp" and parallel:
                part["rows"][0]["d"]["sub"] = "reads the same input as attention"
            facts.update({k: v for k, v in part.items() if k not in ("rows", "plus")})
            rows.append({"k": role, "rows": part["rows"]})
            if part["plus"]:
                rows.append({"k": add_key(), "d": plus(), "built_in": True})
        else:                       # nothing it knows: shown as it is, with where it reads from
            mods = [(f"{path}.{x['path']}", x["m"]) for x in ev if x["m"] is not None]
            steps = parts[name]["steps"] if name in parts else _steps(ev, tags, shapes)
            title = {"math": "Arithmetic", "scale": "Scale"}.get(kind) or (
                "Per-layer input" if kind == "loose" and any("per_layer" in x["path"] for x in ev if x["m"] is not None) else
                " → ".join(dict.fromkeys(_last(x["path"]) for x in ev if x["m"] is not None)) or _act_name(name) if kind == "loose" else
                _last(name) if name in parts or "." not in name else ": ".join(name.rsplit(".", 1)))
            before = [k for k in sorted(feeds[n]) if k != n - 1]
            text = steps + ("\nreads " + " and ".join(dict.fromkeys(called(k) for k in before[:3])) if before and n else "")
            box = _box("part:" + title, title, text.strip(), mods or [])
            box["info"] = box["info"] or _ran(path, ev)
            goes = [k for k in range(n + 1, len(items)) if n in feeds[k]]
            if goes and goes != [n + 1]:
                box["note"] = "Its result goes to " + " and ".join(dict.fromkeys(called(k) for k in goes[:3])) + "."
            rows.append({"k": "part:" + title, "d": box | out})
    for r in rows:
        r.pop("built_in", None)
    # 4. nothing may be left out
    if -1 not in set().union(*feeds):
        doubts.append("its output does not lead back to its input")
    used = set(flow["used"])
    for e in flow["chain"]:
        if e["m"] is not None:
            used |= {id(p) for p in e["m"].parameters()}
    left = sorted({n.rpartition(".")[0] or n for n, p in block.named_parameters() if id(p) not in used})
    asleep = sorted({n.split(".")[0] for n in left if not any(x["m"] is not None and (x["path"] + ".").startswith(n.split(".")[0] + ".") for x in flow["events"])
                     and n not in block._parameters})
    left = [n for n in left if n.split(".")[0] not in asleep]
    if asleep:
        remarks.append(f"{', '.join(asleep)} did not run for plain text, so it is not drawn")
    if left:
        doubts.append(f"{', '.join(left[:4])} did nothing for the result on 4 tokens, so it is not drawn")
    return rows, facts, {n: r for n, r in roles.items() if r}, doubts, remarks


def _top(model, name):
    """The part of the whole model that a weight belongs to, e.g. model.vision_tower."""
    way, m = [], model
    for step in name.split(".")[:-1]:
        way.append(step)
        m = getattr(m, step)
        if len(way) > 1 or not list(m.children()):
            break
    return ".".join(way) or name


def _split_over(model, blocks):
    """Names of lists right next to the blocks with as many layers and weights of their own: XLM has one for attention and one for MLPs."""
    home = next((m for m in model.modules() if any(c is blocks for c in m.children())), None)
    return [n for n, c in home.named_children() if c is not blocks and isinstance(c, nn.ModuleList) and len(c) == len(blocks) > 1
            and all(_count(x) for x in c)] if home is not None else []


def _verdict(model, blocks, info, doubts, remarks, times, keeps, sees, sure, lost):
    """Did the drawing pass its checks? Every check compares it with what the model really did."""
    notes, asides = {}, {}
    for lists, into in ((doubts, notes), (remarks, asides)):
        for i, some in enumerate(lists):
            for d in dict.fromkeys(some):
                into.setdefault(d, []).append(i)
    n, every = len(blocks), lambda idx: "Every block" if len(idx) == len(blocks) > 1 else f"Block{'s' * (len(idx) > 1)} {_span(idx)}"
    wrong = [f"{every(idx)}: {d}." for d, idx in notes.items()]
    odd = [i for i, k in enumerate(times) if k < 1]
    if odd:
        wrong.append(f"{every(odd)}: ran {-times[odd[0]]} times for one text, not always in the same way. The drawing shows the last run.")
    proven = [i for i, x in enumerate(info) if x.get("proof") is True]
    rest = [i for i, x in enumerate(info) if x.get("proof") == "rest"]
    unproven = [i for i, x in enumerate(info) if x.get("heads") and x.get("proof") is None]
    if unproven:
        wrong.append(f"{every(unproven)}: the attention could not be worked out again, so only its steps and sizes were read.")
    beside = _split_over(model, blocks)
    if beside:
        wrong.append(f"This model keeps the parts of a block in separate lists. Only one of them is drawn as the block, without {', '.join(beside)}.")
    said = []
    if not notes and not beside:
        said.append("Every step from the input to the output of each block is drawn, and every weight in it is accounted for.")
    if proven:
        said.append(f"The attention was worked out again from the Q, K and V in the drawing, and gave the model's own result ({len(proven)} of {n} blocks).")
    if rest:
        said.append(f"{every(rest)}: the scores of the attention times V gave the model's own result. How the scores are made was read from the "
                    "steps, not worked out again.")
    kept = _kept(model, n)
    if kept and not any(x.get("attn") == "MLA" for x in info):
        differ = [i for i in range(n) if kept[i] is not None and kept[i] != keeps[i]]
        unseen = [i for i in differ if not info[i].get("heads")]
        if unseen:
            wrong.append(f"{every(unseen)}: the model stores K and V here, but layersmith could not tell how its attention works.")
        elif differ:
            wrong.append(f"{every(differ)}: the model stores {_n(kept[differ[0]])} K and V numbers per token, the drawing says {_n(keeps[differ[0]])}.")
        elif any(keeps):
            said.append("The sizes of K and V are those the model stores.")
    again = [i for i, k in enumerate(times) if k > 1]
    if again:
        said.append(f"{every(again)}: runs {times[again[0]]} times for one text, each time in the same way.")
    more = [i for i, x in enumerate(info) if x.get("extra") and x.get("proof") is not False]
    if more:
        said.append(f"{every(more)}: something is added to the scores of the attention. It is drawn as a step of its own.")
    said += [f"{every(idx)}: {d}." for d, idx in asides.items()]
    picks = {}
    for i, x in enumerate(info):
        if x.get("picks"):
            picks.setdefault(x["picks"], []).append(i)
    said += [f"{every(idx)}: picks which earlier tokens it looks at, {_n(k)} at most." for k, idx in picks.items()]
    if any(sees) or picks or any(x.get("heads") and i not in sure for i, x in enumerate(info)):
        told = [i for i in range(n) if info[i].get("heads") and i not in sure]
        if told:
            said.append(f"{every(told)}: how far back it sees comes from the model's settings. Measuring it would take too long here.")
        else:
            said.append("How far back each block sees was measured, not taken from the model's settings.")
    if lost:
        said.append("Not used for text, so not drawn: " + ", ".join(lost[:4]) + (", …" if len(lost) > 4 else "") + ".")
    return {"ok": not wrong, "wrong": wrong, "said": said}


def _kept(model, n):
    """K and V numbers per token that the model stores for every block, None where it stores none, or None if it does not say."""
    try:
        table = model.get_input_embeddings().weight
        ids = torch.tensor([[11, 25]], device=table.device) % table.shape[0]
        mode = [m for m in model.modules() if m.training]
        model.eval()
        try:
            with torch.no_grad():
                layers = model(input_ids=ids, use_cache=True).past_key_values.layers
        finally:
            for m in mode:
                m.training = True
        out = [None] * n
        for i, l in enumerate(layers[:n]):
            k, v = getattr(l, "keys", None), getattr(l, "values", None)
            if torch.is_tensor(k) and k.dim() == 4 and k.numel():
                out[i] = k.shape[1] * k.shape[3] + v.shape[1] * v.shape[3]
        return out
    except Exception:
        return None


def _span(idx):
    runs = []
    for i in idx:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    text = [f"{a} to {b}" if a != b else str(a) for a, b in runs]
    return ", ".join(text[:4]) + (", …" if len(text) > 4 else "")


def _scan(params, tick=lambda share: None):
    """(weights looked at, how many are zero, how many are NaN or infinite). Packed 4 or 8-bit weights are skipped."""
    seen = zeros = broken = 0
    params = list(params)
    for p in params:
        tick(1 / len(params))
        if p.is_floating_point():
            seen += p.numel()
            zeros += int((p == 0).sum())
            broken += int((~torch.isfinite(p)).sum())
    return seen, zeros, broken


def _share_out(block, path, rows, roles):
    """Write on every box how many parameters it holds, each one counted once. Gives the names that no box holds."""
    free = {id(p): (n, p) for n, p in block.named_parameters()}

    def take(box):
        mine = []
        for i in box.get("info") or ():
            way = i["path"][len(path) + 1:]
            try:
                m = block.get_submodule(way) if way and i["path"].startswith(path + ".") else None
            except AttributeError:
                m = None
            if m is None and i["cls"] in ("weight", "_Weight"):
                m = nn.ParameterList([dict(block.named_parameters())[way]])
                i["cls"] = "weight"
            if m is None or i["cls"].startswith("ran as"):
                continue
            i.update(_tally(m.parameters()))
            mine += [free.pop(id(p))[1] for p in m.parameters() if id(p) in free]
        if mine:
            box.update(_tally(mine))
        return mine

    def rest(inside=""):
        """What is left over: weights that are used on their own, without a layer around them."""
        names = [k for k, (n, _) in free.items() if n.startswith(inside)]
        left = [free.pop(k) for k in names]
        if not left:
            return None
        own = lambda n: _last(n.rpartition(".")[0] if n.rpartition(".")[2] in ("weight", "bias") and "." in n else n)
        names = list(dict.fromkeys(own(n) for n, _ in left))
        return _tally(p for _, p in left) | {"names": ", ".join(names[:3]) + (", …" if len(names) > 3 else ""), "all": [p for _, p in left]}

    for r in rows:
        if "rows" not in r:
            take(r["d"])
            continue
        mine = []
        for x in r["rows"]:
            for box in x["d"].get("pair") or [x["d"]]:
                mine += take(box) if box else []
        label = r["rows"][0]["d"]
        homes = {i["path"][len(path) + 1:].split(".")[0] for x in r["rows"] for d in x["d"].get("pair") or [x["d"]] if d for i in d.get("info") or ()}
        for name in [k for k, v in roles.items() if v == r["k"] and k.split(".")[0] in homes]:
            left = rest(name + ".")
            if left:
                mine += left.pop("all")
                label["rest"] = left
        if mine:
            label.update(_tally(mine))
    ran = [n for n in {n.split(".")[0] for n, _ in free.values()} if "." in next(x for x, _ in free.values() if x.split(".")[0] == n)]
    left = rest()
    if left and ran:            # say cross_attn, not the names of all layers inside it
        gone = {id(p) for p in left["all"]}
        ran = [n for n in ran if all(id(p) in gone for p in block.get_submodule(n).parameters())]
        tops = dict.fromkeys(n.split(".")[0] if n.split(".")[0] in ran else _last(n) for n, p in block.named_parameters() if id(p) in gone)
        left["names"] = ", ".join(list(tops)[:3]) + (", …" if len(tops) > 3 else "")
    return left and {k: v for k, v in left.items() if k != "all"}


def _norms(block, roles):
    """The L1 and L2 norm of all weights of a block, the L2 norms of its weight tensors added up, and the same for its parts. None if some weights are packed in 4 or 8 bits."""
    none = dict.fromkeys(("l1", "l2", "magnitude", "l1_parts", "l2_parts", "magnitude_parts"))
    names = list(block.named_parameters())
    if not names or not all(p.is_floating_point() for _, p in names):
        return none
    one, two, added = ({"attn": 0.0, "mlp": 0.0, "other": 0.0} for _ in range(3))
    for path, p in names:
        part = next((r for n, r in roles.items() if path.startswith(n + ".")), "other")
        exact = torch.float32 if p.device.type == "mps" else torch.float64      # millions of small numbers are added up
        one[part] += torch.linalg.vector_norm(p.detach(), 1, dtype=exact).item()
        length = torch.linalg.vector_norm(p.detach(), 2, dtype=exact).item()
        two[part] += length ** 2
        added[part] += length
    if not all(math.isfinite(x) for x in (*one.values(), *two.values())):
        return none
    return {"l1": sum(one.values()), "l2": math.sqrt(sum(two.values())), "magnitude": sum(added.values()), "magnitude_parts": added, "l1_parts": one, "l2_parts": {k: math.sqrt(x) for k, x in two.items()}}


def _weigh(blocks, ends, roles, cfg, tick):
    """Numbers for every block: its weights, their norms, how many are zero, their usual size, and how far it moves a token."""
    n, top, _ = _experts(cfg)
    real = lambda x: x if x is not None and math.isfinite(x) else None
    out = []
    for i, b in enumerate(blocks):
        got = {"attn": 0, "mlp": 0, "other": 0}
        for name, role in roles[i].items():
            got[role] += _count(b.get_submodule(name))
        got["other"] = _count(b) - got["attn"] - got["mlp"]
        active = 0
        for path, p in b.named_parameters():
            if p.dim() < 2:
                continue
            if "expert" in path and "shared" not in path:
                if not isinstance(n, int) or not isinstance(top, int) or not n:
                    active = None
                    break
                active += p.numel() * min(top, n) // n
            else:
                active += p.numel()
        got["active"] = active
        got.update(_norms(b, roles[i]))
        seen, zeros, _ = _scan(b.parameters())
        got["zeros"] = zeros / seen if seen else None
        big = [p.detach() for p in b.parameters() if p.is_floating_point() and p.dim() >= 2]
        count = sum(p.numel() for p in big)
        got["rms"] = real(math.sqrt(sum(p.float().pow(2).sum().item() for p in big) / count)) if count else None
        x, y = ends.get(i, (None, None))[:2]
        fits = x is not None and y is not None and x.shape == y.shape
        got["move"] = real(((y - x).norm(dim=-1) / x.norm(dim=-1)).median().item()) if fits else None
        out.append(got)
        tick(1)
    return out


class _Looks(TorchFunctionMode):
    """Notes for every block how many tokens the last token looks at, and if these are simply the last ones.

    It reads the mask or the attention weights that the model really used."""

    def __init__(self, tokens):
        super().__init__()
        self.tokens, self.block, self.seen = tokens, None, {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = getattr(func, "__name__", "")
        if self.block is None or self.block in self.seen or name not in ("scaled_dot_product_attention", "softmax"):
            return out
        n, sight = self.tokens, None
        if name == "softmax":
            if not (torch.is_tensor(out) and out.dim() >= 3 and out.shape[-2] == n and out.shape[-1] >= n):
                return out
            sight = (args[0] if args else kwargs["input"]) > -9e3   # the scores: a small share can round to 0, a mask is far below
        else:
            query = args[0] if args else kwargs["query"]
            if query.shape[-2] != n:
                return out
            mask = args[3] if len(args) > 3 else kwargs.get("attn_mask")
            if mask is None:
                self.seen[self.block] = n, True
                return out
            sight = mask if mask.dtype == torch.bool else mask > -1e3
        # scores can have more columns than tokens, at the start or at the end (a sink): a token never sees a later one
        rows = sight[..., -4:, :].flatten(0, -3).any(0)             # the last 4 tokens, over all heads
        rows = rows[:, :n] if not rows[:, :n].triu(n - 3).any() else rows[:, -n:]
        far = int(rows[-1].sum())
        place = torch.arange(n, device=rows.device)
        last = torch.stack([(place <= r) & (place > r - far) for r in range(n - 4, n)])
        self.seen[self.block] = far, bool((rows == last).all())
        return out


class _Enough(Exception):
    pass


def _look(model, blocks, tokens, wanted):
    """{block: how many of these tokens the last one looks at}, running no further than the last wanted block."""
    mode, handles = _Looks(tokens), []
    table = model.get_input_embeddings().weight
    ids = (torch.arange(tokens, device=table.device) * 7 + 11)[None] % table.shape[0]

    def leave(i):
        mode.block = None
        if i >= max(wanted):
            raise _Enough
    for i, b in enumerate(blocks):
        handles.append(b.register_forward_pre_hook(lambda m, a, i=i: setattr(mode, "block", i)))
        handles.append(b.register_forward_hook(lambda m, a, o, i=i: leave(i)))
    training = [m for m in model.modules() if m.training]
    try:
        model.eval()
        with torch.no_grad(), mode:
            _run(model, ids)
    except _Enough:
        pass
    finally:
        for h in handles:
            h.remove()
        for m in training:
            m.training = True
    return mode.seen


def _measure_reach(model, cfg, blocks, info, sees):
    """How far back every block really sees: (tokens or None for all, the blocks where this was measured)."""
    names = [k for k in dict.fromkeys(["sliding_window", "attention_window_size", "window_size", *getattr(cfg, "__dict__", {})])
             if "window" in k and type(_cfg(cfg, k)) is int and _cfg(cfg, k) > 0]
    attending = [i for i, x in enumerate(info) if x.get("heads")]
    if not names or not attending:
        return sees, set(attending)         # there is no window to look for
    sees, sure, tokens = list(sees), set(), 8

    def note(i, far, last, size):
        """far tokens were seen: the last ones, or some that the block picks itself."""
        sure.add(i)
        sees[i] = size if last else None
        if not last:
            info[i]["picks"] = size
    # a window of 2 for a moment, one setting after the other: a few tokens show which blocks obey it
    whole = {}
    for k in names:
        size = _cfg(cfg, k)
        if size <= tokens:
            continue
        holders = [m for m in model.modules() if type(m.__dict__.get(k)) is int]
        kept = [(m, m.__dict__[k]) for m in holders]
        try:
            for m in (cfg, *holders):
                setattr(m, k, 2)
            seen = _look(model, blocks, tokens, attending)
        except Exception:
            seen = {}
        finally:
            setattr(cfg, k, size)
            for m, v in kept:
                setattr(m, k, v)
        for i, (far, last) in seen.items():
            if i in attending and i not in sure:
                if far < tokens:
                    note(i, far, last, size + far - 2)
                else:
                    whole.setdefault(i, k)
    # the settings and this agree that these see everything
    sure |= {i for i in whole if i not in sure and not sees[i]}
    # the settings speak of a window that did not show up: only a text longer than the window can tell
    open_ = [i for i in attending if i not in sure]
    kinds, said = {}, list(sees)
    for i in open_:
        kinds.setdefault(said[i], i)
    longest = max(_cfg(cfg, k) for k in names)
    if open_ and (longest + 2) * sum(_count(b) for b in blocks[:max(kinds.values()) + 1]) < 3e11:
        size = max(longest + 2, tokens)
        try:
            seen = _look(model, blocks, size, list(kinds.values()))
        except Exception:
            seen = {}
        for i in open_:
            found = seen.get(i, seen.get(kinds[said[i]]))
            if found and found[0] >= size:
                sure.add(i)
                sees[i] = None
            elif found:
                note(i, *found, found[0])
    return sees, sure


def _sees_ahead(model):
    """Does the first token notice it when the last one changes? Then this model looks at later tokens too, like BERT."""
    table = model.get_input_embeddings().weight
    ids = torch.tensor([[11, 25, 7, 42], [11, 25, 7, 99]], device=table.device) % table.shape[0]
    training = [m for m in model.modules() if m.training]
    try:
        model.eval()
        with torch.no_grad():
            a, b = (_exact(_tensor(getattr(o, "logits", None) if hasattr(o, "logits") else o)[0, 0]).nan_to_num() for o in (
                _run(model, x[None]) for x in ids))
        return bool((a - b).abs().max() > 1e-4 * a.abs().max())
    except Exception:
        return False
    finally:
        for m in training:
            m.training = True


def _reach(cfg, blocks, info):
    """(does the cache of this block slide, how many tokens back it sees or None for all, the window) for every block."""
    types, window = list(getattr(cfg, "layer_types", None) or []), _cfg(cfg, "sliding_window", "attention_window_size")
    for i, b in enumerate(blocks[:len(types)]):         # transformers 4 lets each block remember its own kind
        own = getattr(b, "attention_type", None)
        types[i] = own if isinstance(own, str) else types[i]
    # without a list per block, a window in the settings counts for every block
    slides = [bool(window) and bool(x.get("heads")) and ("sliding" in types[i] if i < len(types) else not types)
              for i, x in enumerate(info)]
    # GPT-Neo marks its short-sighted blocks on the attention itself; its cache still keeps every token
    local = _cfg(cfg, "window_size")
    sees = [window if s else local if any(getattr(m, "attention_type", None) == "local" for m in b.modules()) else None
            for s, b in zip(slides, blocks)]
    return slides, sees, window


def inspect_model(model, name=None, progress=False, _tell=None):
    """Read one model, loaded or by its Hugging Face name, into a plain dict that the page can draw.

    progress=True shows a bar while the model runs and its weights are checked.
    """
    repo = {}
    if isinstance(model, str):
        repo = {} if Path(model).exists() else {"repo": model}
        name = name or model.rstrip("/").split("/")[-1]
        model = _download(model, _tell)
    if not hasattr(model, "config") or not hasattr(model, "get_input_embeddings"):
        raise TypeError(f"{type(model).__name__} is not a Hugging Face language model. Give a loaded model or its name.")
    if any(p.is_meta for p in model.parameters()):
        raise ValueError(f"{type(model).__name__} has no weights in memory (some are on the meta device). Load it fully first.")
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    name = str(name or "").strip() or str(getattr(model.config, "_name_or_path", "") or type(model).__name__).rstrip("/").split("/")[-1]
    with _whole_blocks(model):
        blocks_name, blocks = _find_blocks(model)
        with _apart(blocks) as same:
            return _read_model(model, name, cfg, blocks_name, blocks, same, progress, _tell) | repo


def _read_model(model, name, cfg, blocks_name, blocks, same, progress, _tell):
    n = len(blocks)
    with tqdm(total=3 * n, desc=name, disable=not progress,
              bar_format="{desc}: {percentage:3.0f}%|{bar}| {elapsed}{postfix}") as bar:
        past = 0

        def step(k=1):
            nonlocal past
            past += k
            bar.update(k)
            if _tell:
                _tell("read", min(past, 3 * n), 3 * n)
        if _tell:
            _tell("read", 0, 3 * n)
        bar.set_postfix_str("running on 4 tokens")
        traced = _trace(model, blocks_name, blocks, cfg, step)
        if traced[-1] is None:
            bar.set_postfix_str("checking the weights")
            read, drawn, roles = [_block(f"{blocks_name}.{i}", b, traced[1][i]) for i, b in enumerate(blocks)], [], []
            roles = [r[2] for r in read]
            stats = _weigh(blocks, traced[2], roles, cfg, step)
            seen, zeros, broken = _scan(model.parameters(), lambda share: step(share * n))
            bar.update(bar.total - bar.n)       # the shares may add up to a hair less
            bar.set_postfix_str("done")
    outside, _, ends, times, error = traced
    if error is not None:
        raise RuntimeError(f"{name} could not run on 4 test tokens, so there is no real order to draw. "
                           f"The model's own error: {type(error).__name__}: {error}") from error

    pre, post, vocab, tied, seen_outside = [], [], None, False, set()
    emb, head = model.get_input_embeddings(), model.get_output_embeddings()
    now, table, ends_params, held = pre, False, 0, {}
    for path, m, shape in outside:
        if path == "__blocks__":
            now = post
            continue
        if m is not None and path != "__steps__" and (blocks_name + ".").startswith(path + "."):
            held.update({id(p): f"{path}.{n}" for n, p in m.named_parameters(recurse=False)})     # the module around the blocks
            continue
        w, out, k = getattr(m, "weight", None), {"out": _shape(shape)}, None
        if path == "__steps__" and m == "+" and now and now[-1]["k"] == "pos":
            now.append({"k": "addpos", "d": {"op": "+", "kind": "+", "sub": "add position to token"} | out})
            continue
        if path == "__steps__":
            now.append({"k": "part:Arithmetic", "d": _box("part:Arithmetic", "Arithmetic", m) | out})
            continue
        if m is emb or isinstance(m, nn.Embedding) and w is emb.weight and not any(x["k"] == "embed" for x in pre):    # T5 has it twice, as one table
            scale = getattr(m, "embed_scale", None)
            scale = float(scale) if scale is not None else 1.0
            k, d = "embed", _box("embed" + str(abs(scale - 1) > 1e-3), "Embedding", f"{_n(w.shape[0])} × {w.shape[1]}" + (
                f", then × {scale:.1f}" if abs(scale - 1) > 1e-3 else ""), [(path, m)])
            ends_params += _count(m)
        elif m is head:
            vocab = _io(m)[1]
            tied = emb is not None and m.weight is emb.weight
            k, d = "head", _box("head", _last(path), f"{_io(m)[0]} → {_n(vocab)}" + (
                ", same weights as embedding" if tied else ""), [(path, m)])
            ends_params += 0 if tied else _count(m)
        elif isinstance(m, nn.Embedding) and not re.search(r"pos|wpe", _last(path).lower()) and w.shape[0] >= min(1000, emb.weight.shape[0] // 2):
            k, d = "embed2", _box("embed2", "Second embedding", f"{_last(path)}, {_n(w.shape[0])} × {_n(w.shape[1])}", [(path, m)])
            ends_params += _count(m)
        elif isinstance(m, nn.Embedding) and re.search(r"token_type|segment", _last(path).lower()):
            k, d = "segment", _box("segment", "Segment table", f"{_last(path)}, {_n(w.shape[0])} × {_n(w.shape[1])}", [(path, m)])
            ends_params += _count(m)
        elif _is_distances(path, m):
            k, d = "distance", _distance_box(path, m)
            ends_params += _count(m)
        elif isinstance(m, nn.Embedding):
            table = True
            k, d = "pos", _box("table", "Learned position table", f"{_last(path)}, max {_n(w.shape[0])} tokens", [(path, m)])
            ends_params += _count(m)
        elif _is_norm(m):
            k, d = "norm", _box(_norm_name(m), _norm_name(m), _last(path), [(path, m)])
        elif _io(m):
            k, d = "proj", _box("proj", _last(path), _arrow(m), [(path, m)])
        elif _count(m) and not re.search(r"rotary", type(m).__name__.lower()):
            k, d = "part:" + _last(path), _box("part:" + _last(path), _last(path), type(m).__name__, [(path, m)])
        if k:
            fresh = _tally(p for p in m.parameters() if id(p) not in seen_outside)
            for i in d["info"]:
                i.update(_tally(m.parameters()))
            now.append({"k": k, "d": d | out | (fresh if fresh["n"] else {})})
            seen_outside.update(id(p) for p in m.parameters())
    vocab = vocab or getattr(cfg, "vocab_size", None)
    has_head = head is not None or any(x["k"] == "proj" and x["d"]["out"].endswith(f"× {_n(vocab or 0)}") for x in post)
    if has_head:
        post.append({"k": "logits", "d": _box("logits", "Logits", f"{_n(vocab)} per token" if vocab else "") | {"out": f"4 × {_n(vocab)}" if vocab else ""}})

    ran = {id(p) for p in blocks.parameters()} | seen_outside | set(held)
    lost = sorted({_top(model, n) for n, p in model.named_parameters() if id(p) not in ran})
    groups, info, drawn = {}, [], []
    for i, b in enumerate(blocks):
        path = f"{blocks_name}.{i}"
        rows, got = read[i][:2]
        # in BERT the first norm comes after the +, inside the attention
        norms = [r["d"]["title"] for r in rows if r["k"].startswith("n")]
        norms += [x["d"]["title"] for r in rows if r["k"] == "attn" for x in r["rows"] if x["k"].startswith("after:") and "norm" in x["k"].lower()]
        got["norms"], got["norm"] = len(norms), next(iter(norms), None)
        for r in rows:
            keys = {x["k"]: x["d"] for x in r.get("rows", [])}
            if r["k"] == "attn" and got.get("heads") and "core" not in keys:
                continue                # a Mamba or convolution next to the real attention
            if r["k"] == "attn":
                got["attn"] = keys["label"]["label"].replace("Attention, ", "") if got.get("heads") else None
                q = keys.get("qkv")
                got["qkv"] = {"fused": "1 fused layer", "separate": "3 separate layers", "q only": "only Q"}.get(q["kind"], "compressed first") if q else None
                got["qknorm"] = "yes" if "qknorm" in keys else "no"
            elif r["k"] == "mlp" and not r.get("extra"):
                got["gate"] = "1 fused layer" if "halves" in keys else "2 separate layers" if keys.get("in", {}).get("pair") else "no gate"
                got["mlp"] = keys["label"]["label"].replace("MLP with ", "")
        info.append(got)
        drawn.append(rows)
    homes = {}              # a few models, such as Zamba, use the same weights in several blocks
    for b in blocks:
        for p in b.parameters():
            homes[id(p)] = homes.get(id(p), 0) + 1
    ahead = _sees_ahead(model)
    slides, sees, window = _reach(cfg, blocks, info)
    sees, sure = _measure_reach(model, cfg, blocks, info, sees)
    for i, (b, rows, near) in enumerate(zip(blocks, drawn, sees)):
        path = f"{blocks_name}.{i}"
        for r in rows:
            if r["k"] == "attn" and any(sees) and any(x["k"] == "core" for x in r["rows"]):
                label = r["rows"][0]["d"]
                label["sub"] = f"sees the last {_n(near)} tokens" if near else "sees all tokens" if ahead else "sees all earlier tokens"
                label["kind"] += ", window" if near else ""
        key = json.dumps(rows, sort_keys=True).replace(f'"{path}.', '"#.').replace(f'"{path}"', '"#"').replace(f'"{path}: ', '"#: ') + str(_signature(b))
        if key not in groups:
            also = _tally(p for p in b.parameters() if homes[id(p)] > 1)
            groups[key] = {"idx": [], "rows": rows, **_tally(b.parameters()), "rest": _share_out(b, path, rows, roles[i]), "also": also if also["n"] else None}
        groups[key]["idx"].append(i)
    groups = [{"idx": g["idx"], "span": _span(g["idx"]), **{k: v for k, v in g.items() if k != "idx"}} for g in groups.values()]

    def each(label, f, unit=""):
        """One value, or the range when blocks differ (for example after pruning)."""
        vals = [v for v in map(f, info) if v is not None]
        if not vals:
            return [label, "–", None]
        uniq = sorted(set(vals))
        show = lambda v: v if isinstance(v, str) else (f"{v:.2f}" if isinstance(v, float) else _n(v)) + unit
        text = show(uniq[0]) if len(uniq) == 1 else " or ".join(map(show, uniq)) if len(uniq) == 2 else (
            f"{len(uniq)} kinds" if isinstance(uniq[0], str) else f"{show(uniq[0])} to {show(uniq[-1])}")
        return [label, text, None if isinstance(vals[0], str) else sum(vals) / len(vals)]

    again = sum(1 for x in info if x.get("reuse") is not None)
    hidden = _cfg(cfg, "hidden_size", "n_embd", "d_model")
    whole = _tally(model.parameters())
    total = whole["n"]
    part = lambda role: _tally({id(p): p for b, r in zip(blocks, roles) for n, x in r.items() if x == role for p in b.get_submodule(n).parameters()}.values())["n"]
    attn_p, mlp_p = part("attn"), part("mlp")
    pos = [x.get("pos") for x in info]
    place = ", ".join(k if pos.count(k) == len(pos) else f"{k} in {pos.count(k)} of {len(pos)} blocks"
                      for k in sorted({p for p in pos if p})) or ("learned table" if table else "–")
    near, far = [w for w, x in zip(sees, info) if w and x.get("heads")], sum(1 for w, x in zip(sees, info) if not w and x.get("heads"))
    rest = len(blocks) - len(near) - far
    count = lambda k, one, many: f"{k} block {one}" if k == 1 else f"{k} blocks {many}"
    if not near and not far:
        reach = "–"
    elif not near and not rest:
        reach = "all tokens, later ones too" if ahead else "all earlier tokens"
    elif not far and not rest:
        reach = f"last {_n(near[0])} tokens"
    else:
        reach = ", ".join(([count(len(near), "sees", "see") + f" last {_n(near[0])}"] if near else []) + (
            [count(far, "sees", "see") + " all"] if far else []) + ([count(rest, "has", "have") + " no known attention"] if rest else []))
    wide = lambda x: x.get("width") if isinstance(x.get("width"), int) else None
    # K and V numbers per token; MLA keeps its one compressed vector and the part of K that RoPE turned
    packed = (_cfg(cfg, "kv_lora_rank") or 0) and cfg.kv_lora_rank + (_cfg(cfg, "qk_rope_head_dim") or 0)
    keeps = [0 if not x.get("kv") or x.get("reuse") is not None else packed if packed and x.get("attn") == "MLA" else x["kv"] * (x["head_dim"] + x["v_dim"]) for x in info]
    stored = keeps
    if ahead:       # it reads all tokens at once, so there is nothing to keep for the next one
        keeps = [0] * len(keeps)
    cached = sum(1 for k in keeps if k)
    cache = sum(k * (min(1000, window) if s else 1000) * 2 for k, s in zip(keeps, slides))
    cache_text = "none, it reads all tokens at once" if ahead else "none found" if not cache else _bytes(cache) + (f" in {cached} of {len(blocks)} blocks" if cached < len(blocks) else "")
    check = _verdict(model, blocks, info, [r[3] for r in read], [r[4] for r in read], times, stored, sees, sure, lost)
    if ahead:
        check["said"].append("Every token also looks at the later ones, as the model is set up now. That was measured: the first token noticed a change in the last.")
    repeats = _repeats(same)
    if repeats:
        check["said"].append(f"The list has {len(blocks)} blocks, but {repeats}: the same block, with the same weights, stands in several places. "
                             "If you did not mean that, look at how the list was put together. With a KV cache, such as in generate(), these "
                             "places can get in each other's way, because they store K and V under the same number.")
    if isinstance(blocks[0], _Joined):
        check["said"].append(f"This model keeps the parts of a block in separate lists ({', '.join(n for n, _ in blocks[0].named_children())}). "
                             "They are drawn together, in the order in which they ran.")
    if held:
        check["said"].append(f"{', '.join(list(held.values())[:3])}: held by the model itself, outside any layer, so there is no box for it.")
    loaded = _loaded_as(model)
    try:
        code = _read_code(model, blocks, [g["idx"][0] for g in groups], roles)
    except Exception:           # the drawing does not need it
        code = None
    active = [b.pop("active") for b in stats]
    used = head_work = None
    if all(a is not None for a in active):
        head_work = math.prod(_io(head)) if head is not None and _io(head) else 0
        used = sum(active) + head_work
    # every new token is scored against each earlier one (Q·K), then mixes that many V vectors
    score = sum(2 * x["heads"] * x["head_dim"] * (min(1000, window) if s else 1000) for x, s in zip(info, slides) if x.get("heads"))
    longest = _cfg(cfg, "max_position_embeddings", "n_positions")
    sizes = sorted(map(_count, blocks))
    num = lambda label, v, text=None: [label, text or (_n(v) if v else "–"), v or None]
    facts = {
        "How it is built": [
            each("Norm", lambda x: x["norm"]),
            each("Norms per block", lambda x: x["norms"]),
            ["Position", place, None],
            each("K, V sharing", lambda x: x.get("attn")),
            each("Q, K, V layers", lambda x: x.get("qkv")),
            ["K, V reused", f"in {again} of {len(blocks)} blocks" if again else "no", None],
            each("Norm on Q and K", lambda x: x.get("qknorm")),
            each("MLP", lambda x: x.get("mlp")),
            each("Gate and up layers", lambda x: x.get("gate")),
            ["Attention reach", reach, None],
            ["Drawing", "checked" if check["ok"] else "partly read", None],
            ["lm_head", "same weights as embedding" if tied else "its own weights" if has_head else "none", None]],
        "Sizes": [
            num("Parameters", total, _big(total)),
            ["Parameters in a block", " to ".join(dict.fromkeys((_big(sizes[0]), _big(sizes[-1])))), sum(sizes) / len(sizes)],
            num("Blocks", len(blocks), str(len(blocks)) + (f", {repeats}" if repeats else "") + (
                f", {len(groups)} different kinds" if len(groups) > 1 else "")),
            num("Token vector size", hidden),
            each("Q heads", lambda x: x.get("heads")),
            each("K, V heads", lambda x: x.get("kv")),
            each("Q heads per K, V head", lambda x: _ratio(x["heads"], x["kv"]) if x.get("heads") and x.get("kv") else None),
            each("Size of one head", lambda x: x.get("head_dim")),
            each("MLP inner size", wide),
            each("Expansion ratio", lambda x: wide(x) / hidden if wide(x) and hidden else None, "×"),
            num("Vocabulary", vocab),
            num("Max tokens", longest)],
        "Memory": [
            num("Weights, as loaded", whole["b"], f"{_bytes(whole['b'])} in {loaded}"),
            num("Weights, 16-bit", total * 2, _bytes(total * 2)),
            num("Weights, 4-bit", total / 2, "about " + _bytes(total / 2)),
            num("KV cache for 1,000 tokens, 16-bit", cache, cache_text)],
        "Work for one new token": [
            num("Multiply-adds in the layers", used, _big(used) if used else "–"),
            num("Multiply-adds in attention scores, 1,000 tokens", score, _big(score) if score else "–"),
            num("Share spent in lm_head", None, f"{head_work / used:.0%}" if used and head_work else "–")],
        "Weight check": [
            num("Weights that are exactly zero", zeros, ("under 0.1%" if zeros / seen < 0.001 else f"{zeros / seen:.1%}") if zeros else "none" if seen else "–"),
            num("NaN or infinite weights", broken, _n(broken) if broken else "none" if seen else "–")],
    }
    memory = {"weights": total, "longest": longest,      # K and V numbers kept per token, and the window if there is one
              "kv": [[k, window if s else None] for k, s in zip(keeps, slides)]}
    share = [ends_params, attn_p, mlp_p, max(total - ends_params - attn_p - mlp_p, 0)]
    return {"name": name, "cls": type(model).__name__, "pre": pre, "post": post, "groups": groups, "n": len(blocks), "path": blocks_name, "check": check, "runs": max(map(abs, times)),
            "split": isinstance(blocks[0], _Joined), "same": same if repeats else None, "repeats": repeats,
            "code": code, "size": whole, "loaded": loaded, "facts": facts, "blocks": stats, "memory": memory, "share": share, "shareText": [_big(v) for v in share]}
