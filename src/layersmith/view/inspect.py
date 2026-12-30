"""Runs a model once on 4 tokens and writes down every step it takes."""
import inspect
import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode
from tqdm.auto import tqdm

from .loading import _download

# ---------------------------------------------------------------- small helpers
def _n(x):
    return f"{x:,}"


def _big(x):
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if x >= size:
            return f"{x / size:.2f}{unit}"
    return str(x)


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


def _count(m):
    return sum(p.numel() for p in m.parameters())


def _is_norm(m):
    return "norm" in type(m).__name__.lower()


def _norm_name(m):
    c = type(m).__name__.lower()
    return "RMSNorm" if "rms" in c else "LayerNorm" if "layernorm" in c else type(m).__name__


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
        info.append({"path": path, "cls": type(m).__name__, "shape": shape, "params": _n(_count(m))})
    return {"kind": kind, "title": title, "sub": sub, "info": info}


# ---------------------------------------------------------------- reading a model
def _find_blocks(model):
    best = None
    for name, m in model.named_modules():
        if not isinstance(m, nn.ModuleList) or len(m) == 0:
            continue
        if re.search(r"vision|visual|image|audio|speech|expert|connector|perceiver|resampler|projector", name):
            continue
        if len(list(m[0].children())) < 2:
            continue
        size = _count(m)
        if best is None or size > best[2]:
            best = (name, m, size)
    if best is None:
        raise ValueError(f"{type(model).__name__}: could not find its list of blocks")
    return best[0], best[1]


def _signature(block):
    return tuple((n, type(m).__name__, _io(m)) for n, m in block.named_modules()) + tuple(
        (n, tuple(p.shape)) for n, p in block.named_parameters())


# ---------------------------------------------------------------- watching one part run
ACTS = r"silu|swish|gelu|relu|tanh|sigmoid|softplus|^mish"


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
    return not list(m.parameters()) and bool(re.search(ACTS, type(m).__name__.lower()))


class _Watch(TorchFunctionMode):
    """Notes every layer and tensor operation inside one attention or MLP, and which
    result feeds which step. That gives the real order, not a guessed one."""

    def __init__(self):
        super().__init__()
        self.on, self.depth = False, 0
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
            tag = ("alibi" if "alibi" in low or low == "position_bias" else "pos" if re.search(r"position|rotary|freqs|cos|sin", low)
                   else "mask" if "mask" in low else "residual" if "residual" in low
                   else "x" if i == 0 or low in ("hidden_states", "x") else "other")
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
        i = len(self.events)
        ev = {"i": i, "name": name, "ins": ins, "m": None, "path": None, **more}
        self.events.append(ev)
        ev["outs"] = [self.node(t, tags, i) for t in outs]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if not self.on or self.depth:
            return func(*args, **kwargs)
        ins = [self.node(t) for t in _flat([args, kwargs])]
        out = func(*args, **kwargs)
        name = getattr(func, "__name__", str(func))
        more = {}
        if (name.endswith("_") and not name.endswith("__")) or name == "__setitem__" or re.fullmatch(r"__i[a-z]+__", name):
            more["target"] = args[0]
        if name == "scaled_dot_product_attention":
            get = lambda i, key: args[i] if len(args) > i else kwargs.get(key)
            more = {"qkv": [self.node(get(i, k)) for i, k in enumerate(("query", "key", "value"))],
                    "masked": get(3, "attn_mask") is not None or bool(get(5, "is_causal")), "scale": get(6, "scale")}
        self.add(name, ins, out, **more)
        return out

    # called by hooks on the layers inside the part
    def enter(self, path, m, args, kwargs):
        if self.on:
            if not self.depth:
                self.calls.append((path, m))
                m._cmp_ins = [self.node(t) for t in _flat([args, kwargs])]
            self.depth += 1

    def leave(self, path, m, out):
        if self.on:
            self.depth -= 1
            if not self.depth:
                self.add(type(m).__name__, m.__dict__.pop("_cmp_ins"), out, m=m, path=path)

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


_last = lambda path: path.split(".")[-1]
_arrow = lambda m: "{} → {}".format(*_io(m))


def _ran(path, events):
    names = list(dict.fromkeys(e["name"].strip("_") for e in events))
    return [{"path": path, "cls": "ran as: " + ", ".join(names), "shape": "", "params": ""}]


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


def _read_attention(w, path, attn, result):
    """Turn the notes of one attention run into rows."""
    ev = w.events
    core = next((e for e in ev if "qkv" in e), None)
    if core:
        q, k, v = core["qkv"]
        inner, out_node = [core], core["outs"][0]
        masked, scale, alibi = core["masked"], core["scale"], False
        root = round(scale ** -2) if scale else w.shapes[q][-1]
    else:
        soft = next((e for e in ev if e["name"] == "softmax" and "x" in w.tags[e["outs"][0]]), None)
        two = lambda e: e["name"] in ("matmul", "__matmul__", "bmm", "baddbmm", "einsum") and sum(
            "x" in w.tags[i] for i in e["ins"]) >= 2
        score = [e for e in w.before(soft["outs"][0]) if two(e)] if soft else []
        weigh = [e for e in ev if soft and e["i"] in w.after(soft["outs"][0]) and two(e)]
        if not score or not weigh:
            return None
        score, weigh = score[-1], weigh[0]
        q, k = [i for i in score["ins"] if "x" in w.tags[i]][-2:]
        from_soft = {n for e in ev if e["i"] in w.after(soft["outs"][0]) for n in e["outs"]} | set(soft["outs"])
        v = next(i for i in weigh["ins"] if i not in from_soft)
        after_score = w.after(score["outs"][0]) | {score["i"]}
        inner = [e for e in w.before(weigh["outs"][0]) if e["i"] in after_score]
        out_node = weigh["outs"][0]
        used = frozenset().union(*(w.tags[i] for e in inner for i in e["ins"]))
        alibi = "alibi" in used
        masked = "mask" in used or any(e["name"].startswith("masked_fill") or e["name"] == "where" for e in inner)
        scaling = getattr(attn, "scaling", None)
        root = round(scaling ** -2) if isinstance(scaling, float) and 0 < scaling < 1 else w.shapes[q][-1]

    b, t = w.shapes[0][0], w.shapes[0][-2]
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
    score_text = f"QKᵀ ÷ √{root}" + (" + ALiBi" if alibi else "") + (", masked" if masked else "")
    core_box = _box("softmax" + ("+alibi" if alibi else ""), "Attention in each head", f"softmax({score_text}) × V")
    core_box["info"] = _ran(path, inner)
    core_box["out"] = _shape(w.shapes[out_node])
    if kv < heads and "repeat" not in picked:
        core_box["note"] = f"The {kv} K, V heads are shared inside this step. They are not copied first."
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
                rows.append({"k": "out", "d": _box("out", _last(e["path"]), _arrow(e["m"]), [(e["path"], e["m"])]) | {"out": _shape(w.shapes[e["outs"][0]])}})
            else:
                name = _norm_name(e["m"]) if _is_norm(e["m"]) else _last(e["path"])
                rows.append({"k": "after:" + name, "d": _box("after:" + name, name, _last(e["path"]), [(e["path"], e["m"])])})
        elif any("residual" in w.tags[i] and "x" not in w.tags[i] for i in e["ins"]):
            plus = True
        elif x_in and w.shapes[e["outs"][0]][-1] == heads * d and w.shapes[x_in[0]][-1] == d and heads > 1:
            box = _box("join", "Join the heads", f"{heads} × {d} → {heads * d}")
            box["info"] = _ran(path, [e])
            box["out"] = _shape(w.shapes[e["outs"][0]])
            rows.append({"k": "join", "d": box})
    kind = "MLA" if latent else "MHA" if kv == heads else "MQA" if kv == 1 else "GQA"
    title = {"MHA": "Attention, one K, V per head"}.get(kind, f"Attention, {kind}")
    rows.insert(0, {"k": "label", "d": {"label": title, "kind": title + (", reuse" if reuse is not None else "")}})
    return {"rows": rows, "plus": plus, "reuse": reuse, "heads": heads, "kv": kv, "head_dim": d, "v_dim": w.shapes[v][-1],
            "pos": "RoPE" if "rope" in picked else "ALiBi" if alibi else None}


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
    rows.insert(0, {"k": "label", "d": {"label": "Mixture of experts", "kind": "moe"}})
    return {"rows": rows, "plus": False, "width": size}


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
    width = _io(down["m"])[0]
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
    done, cut = set(), None
    if gated and len(ups) == 1:
        cut = next((e for e in chain if e["name"].strip("_") in ("chunk", "split", "tensor_split") and len(e["outs"]) == 2), None)
    for e in chain:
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
    rows.insert(0, {"k": "label", "d": {"label": label, "kind": label}})
    return {"rows": rows, "plus": plus, "width": width}


# ---------------------------------------------------------------- running the model once
def _parts(block):
    """The layers of a block. A wrapper that holds the norms and the attention together, as in DBRX, is opened up."""
    for name, m in block.named_children():
        inner = list(m.named_children())
        if "norm" in type(m).__name__.lower() and any(_role(n, x) == "attn" for n, x in inner):
            yield from ((f"{name}.{n}", x) for n, x in inner)
        else:
            yield name, m


def _experts(cfg):
    """(number of experts, how many run for each token, their inner size), None where the settings do not say."""
    look = lambda *names: _cfg(cfg, *names, default=_cfg(getattr(cfg, "ffn_config", None), *names))
    return (look("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"),
            look("num_experts_per_tok", "moe_top_k", "num_experts_per_token"),
            look("moe_intermediate_size", "intermediate_size", "ffn_hidden_size"))


def _role(name, m):
    name = _last(name)
    if re.search(r"dropout|identity", type(m).__name__.lower()):
        return None
    if _is_norm(m):
        return "norm"
    # these mix several copies of the token vector around the attention and the MLP, whatever they are named after
    if re.search(r"hyper_?connection|residual$", type(m).__name__.lower()):
        return None
    attn, mlp = r"attn|attention|mixer|mamba|ssm|recurrent|temporal|conv", r"mlp|ffn|feed_?forward|moe|ff\b"
    # the name in the block says more than the class: GptOssMLP has "ssm" in it, RecurrentGemmaMlp "recurrent"
    for text, order in ((name.lower(), (("attn", attn), ("mlp", mlp))), (type(m).__name__.lower(), (("mlp", mlp), ("attn", attn)))):
        for role, words in order:
            if re.search(words, text):
                return role
    return "mlp" if _io(m) or _is_act(m) else None


def _trace(model, blocks_name, blocks, cfg, tick):
    outside, inside = [], [[] for _ in blocks]
    ends, parts, handles = {}, {}, []
    watch = _Watch()
    hook = lambda m, f: handles.append(m.register_forward_hook(f, with_kwargs=True))
    pre = lambda m, f: handles.append(m.register_forward_pre_hook(f, with_kwargs=True))
    first = lambda a, k: a[0] if a else k.get("hidden_states")

    for name, m in model.named_modules():
        if name == blocks_name or name.startswith(blocks_name + "."):
            continue
        if not list(m.children()) or _is_norm(m):
            hook(m, lambda m, a, k, o, name=name: outside.append((name, m, _tensor(o).shape if _tensor(o) is not None else ())))
    pre(blocks[0], lambda m, a, k: outside.append(("__blocks__", None, ())))

    def count(*_):
        tick(1)             # returns nothing: a value here would replace the block's output

    def finish(i, name, role, path, m, out):
        watch.on = False
        got = None
        try:
            result = watch.node(_tensor(out))
            if role == "attn":
                got = _read_attention(watch, path, m, result)
            elif any("expert" in p[len(path):] for p, _ in watch.calls):
                got = _read_moe(path, watch.calls, cfg)
            else:
                got = _read_mlp(watch, path, m, result)
        except Exception:           # unknown design: fall through to the plain list
            got = None
        if got is None:
            got = {"rows": _generic(path, watch.layers(), type(m).__name__), "plus": False}
        parts[i, name] = got
        watch.ids = watch.keep = watch.events = watch.shared = watch.owner = None

    for i, block in enumerate(blocks):
        hook(block, lambda m, a, k, o, i=i: ends.__setitem__(
            i, (_copy(first(a, k)), _copy(o), _tensor(first(a, k)))))
        hook(block, count)
        for name, m in _parts(block):
            role, path = _role(name, m), f"{blocks_name}.{i}.{name}"
            hook(m, lambda m, a, k, o, i=i, name=name: inside[i].append(
                (name, m, _copy(first(a, k)), _copy(o), _tensor(first(a, k)), _tensor(o))))
            if role in ("attn", "mlp") and list(m.children()):
                pre(m, lambda m, a, k, path=path, i=i: watch.start(m, a, k, path, i))
                for n, sub in m.named_modules():
                    if n and (not list(sub.children()) or _io(sub) or _is_norm(sub)) and not isinstance(sub, nn.ModuleList):
                        pre(sub, lambda s, a, k, p=f"{path}.{n}": watch.enter(p, s, a, k))
                        hook(sub, lambda s, a, k, o, p=f"{path}.{n}": watch.leave(p, s, o))
                hook(m, lambda m, a, k, o, i=i, name=name, role=role, path=path: finish(i, name, role, path, m, o))

    was_training = [m for m in model.modules() if m.training]
    try:
        model.eval()
        table = model.get_input_embeddings().weight
        ids = torch.tensor([[11, 25, 7, 42]], device=table.device) % table.shape[0]
        with torch.no_grad(), watch:
            # transformers 4 hands K and V to later blocks through the cache only
            model(input_ids=ids, use_cache=any(getattr(m, "is_kv_shared_layer", False) is True for m in blocks.modules()))
        return outside, inside, ends, parts, None
    except Exception as e:
        return outside, inside, ends, parts, e
    finally:
        for h in handles:
            h.remove()
        for m in model.modules():
            m.__dict__.pop("_cmp_ins", None)
        for m in was_training:
            m.training = True


def _block(path, events, ends, parts):
    """One block as rows. The '+' signs are found from the real numbers."""
    seq = []
    for name, m, x, y, x_raw, y_raw in events:
        role = _role(name, m)
        if role is None:
            continue
        if role == "mlp" and name not in parts:       # MLP layers kept loose in the block
            if seq and seq[-1][0] == "mlp" and seq[-1][1] is None:
                seq[-1][2].append((f"{path}.{name}", m))
                seq[-1][4], seq[-1][6] = y, y_raw
            else:
                seq.append(["mlp", None, [(f"{path}.{name}", m)], x, y, x_raw, y_raw])
        else:
            seq.append([role, name, m, x, y, x_raw, y_raw])

    def same(a, b, a_raw, b_raw, sure):
        """The same result? When the numbers cannot tell (all zero, or NaN), ask if it is the same memory."""
        return _is(a, b) and (sure or _same_memory(a_raw, b_raw))

    r, r_raw = ends[0], ends[2]
    pending, outs, adds, parallel, scaled = None, [], set(), False, False
    raws, pending_raw = [], None
    for i, (role, name, m, x, y, x_raw, y_raw) in enumerate(seq):
        if pending is not None and x is not None and r is not None and x.shape == r.shape == pending.shape:
            real = _finite(x) and _finite(pending)
            sure = real and bool(pending.any())
            if _is(x, pending) and _same_memory(x_raw, pending_raw):
                pass                    # handed straight on, nothing was added
            elif same(x, r, x_raw, r_raw, sure) or any(same(x, o, x_raw, w, sure) for o, w in zip(outs[:-1], raws)):
                parallel = True
            elif not same(x, pending, x_raw, pending_raw, real):
                adds.add(i)
                scaled = scaled or real and abs(_factor(x, r, pending) - 1) > 0.1
                r, r_raw = x, x_raw
        if y is not None:
            pending, pending_raw = y, y_raw
        outs.append(y)
        raws.append(y_raw)
    built_in = {i for i, e in enumerate(seq) if e[1] in parts and parts[e[1]]["plus"]}
    end_add = not built_in and pending is not None and not (_is(ends[1], pending) and _finite(pending))

    where = {role: next((i for i, e in enumerate(seq) if e[0] == role), None) for role in ("attn", "mlp")}
    a, b = where["attn"], where["mlp"]
    plus = lambda t: {"op": "+", "sub": t, "kind": "+", "out": _shape(ends[1].shape)}
    word = "add both to token" if parallel else "add to token, scaled" if scaled else "add to token"
    rows, facts = [], {}
    for i, e in enumerate(seq):
        done = {x["k"] for x in rows}
        if i in adds:
            rows.append({"k": "add2" if "mlp" in done and "attn" in done else "add1", "d": plus(word)})
            done = {x["k"] for x in rows}
        if e[0] == "norm":
            if b is not None and i > b:
                key = "n5" if "add2" in done else "n4"
            elif a is not None and i > a:
                key = "n3" if "add1" in done or parallel or i + 1 == b and not adds else "n2"
            else:
                key = "n1"
            rows.append({"k": key, "d": _box(_norm_name(e[2]), _norm_name(e[2]), e[1], [(f"{path}.{e[1]}", e[2])]) | {"out": _shape(e[4].shape)}})
            continue
        if e[1] is None:
            act = next((_act_name(type(m).__name__) for _, m in e[2] if _is_act(m)), None)
            extra = any(x[0] == "mlp" and x[1] is not None for x in seq)        # the block has a real MLP, so these are something else
            second = extra and any("per_layer" in p for p, _ in e[2])
            title = "Per-layer input" if second else "Extra layers" if extra else f"MLP with {act}" if act else "MLP"
            part = {"rows": _generic(path, e[2], title), "plus": False}
            if second:
                part["rows"][0]["d"]["sub"] = "mixes in this block's own token vector"
            lin = [m for _, m in e[2] if _io(m)]
            if act and len(lin) == 2 and len(e[2]) == 3 and not extra:     # the plain up, bend, down pattern
                for row, key, kind in zip(part["rows"][1:], ("in", "act", "out"), ("plain", "plain", "down")):
                    row["k"], row["d"]["kind"] = key, kind
            if not extra:
                part["width"] = _io(lin[0])[1] if lin else None
        else:
            part = parts.get(e[1]) or {"rows": _generic(path, [(f"{path}.{e[1]}", e[2])], e[1]), "plus": False}
        if e[3] is not None and part["rows"]:
            width = e[3].shape[-1]
            box = _box("input", "Input", f"tokens × {_n(width)}") | {"out": _shape(e[3].shape)}
            box["note"] = f"Each token comes in as {_n(width)} numbers."
            part["rows"].insert(1, {"k": "input", "d": box})
        if e[0] == "mlp" and parallel:
            part["rows"][0]["d"]["sub"] = "reads the same input as attention"
        facts.update({k: v for k, v in part.items() if k not in ("rows", "plus")})
        rows.append({"k": e[0], "rows": part["rows"]} | ({"extra": True} if e[1] is None and extra else {}))
        if i in built_in:
            rows.append({"k": "add1" if e[0] == "attn" else "add2", "d": plus(word)})
    if end_add:
        rows.append({"k": "add2", "d": plus(word)})
    return rows, facts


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


def _weigh(blocks, ends, cfg, tick):
    """Numbers for every block: its weights, how many are zero, their usual size, and how far it moves a token."""
    n, top, _ = _experts(cfg)
    real = lambda x: x if x is not None and math.isfinite(x) else None
    out = []
    for i, b in enumerate(blocks):
        got = {"attn": 0, "mlp": 0, "other": 0}
        for name, m in _parts(b):
            role = _role(name, m)
            got[role if role in got else "other"] += _count(m)
        got["other"] += _count(b) - got["attn"] - got["mlp"] - got["other"]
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
        seen, zeros, _ = _scan(b.parameters())
        got["zeros"] = zeros / seen if seen else None
        big = [p.detach() for p in b.parameters() if p.is_floating_point() and p.dim() >= 2]
        count = sum(p.numel() for p in big)
        got["rms"] = real(math.sqrt(sum(p.float().pow(2).sum().item() for p in big) / count)) if count else None
        x, y = ends[i][:2]
        fits = x is not None and y is not None and x.shape == y.shape
        got["move"] = real(((y - x).norm(dim=-1) / x.norm(dim=-1)).median().item()) if fits else None
        out.append(got)
        tick(1)
    return out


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
    blocks_name, blocks = _find_blocks(model)
    n = len(blocks)
    with tqdm(total=3 * n, desc=name, disable=not progress,
              bar_format="{desc}: {percentage:3.0f}%|{bar}| {elapsed}{postfix}") as bar:
        read = 0

        def step(k=1):
            nonlocal read
            read += k
            bar.update(k)
            if _tell:
                _tell("read", min(read, 3 * n), 3 * n)
        if _tell:
            _tell("read", 0, 3 * n)
        bar.set_postfix_str("running on 4 tokens")
        traced = _trace(model, blocks_name, blocks, cfg, step)
        if traced[-1] is None:
            bar.set_postfix_str("checking the weights")
            stats = _weigh(blocks, traced[2], cfg, step)
            seen, zeros, broken = _scan(model.parameters(), lambda share: step(share * n))
            bar.update(bar.total - bar.n)       # the shares may add up to a hair less
            bar.set_postfix_str("done")
    outside, inside, ends, parts, error = traced
    if error is not None:
        raise RuntimeError(f"{name} could not run on 4 test tokens, so there is no real order to draw. "
                           f"The model's own error: {type(error).__name__}: {error}") from error

    pre, post, vocab, tied = [], [], None, False
    emb, head = model.get_input_embeddings(), model.get_output_embeddings()
    now, table, ends_params = pre, False, 0
    for path, m, shape in outside:
        if path == "__blocks__":
            now = post
            continue
        w, out, k = getattr(m, "weight", None), {"out": _shape(shape)}, None
        if m is emb:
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
        elif isinstance(m, nn.Embedding):
            table = True
            k, d = "pos", _box("table", "Learned position table", f"{_last(path)}, max {_n(w.shape[0])} tokens", [(path, m)])
            ends_params += _count(m)
        elif _is_norm(m):
            k, d = "norm", _box(_norm_name(m), _norm_name(m), _last(path), [(path, m)])
        elif _io(m):
            k, d = "proj", _box("proj", _last(path), _arrow(m), [(path, m)])
        if k:
            now.append({"k": k, "d": d | out})
    vocab = vocab or getattr(cfg, "vocab_size", None)
    has_head = head is not None or any(x["k"] == "proj" and x["d"]["out"].endswith(f"× {_n(vocab or 0)}") for x in post)
    if has_head:
        post.append({"k": "logits", "d": _box("logits", "Logits", f"{_n(vocab)} per token" if vocab else "") | {"out": f"4 × {_n(vocab)}" if vocab else ""}})

    groups, info, drawn = {}, [], []
    for i, b in enumerate(blocks):
        path = f"{blocks_name}.{i}"
        rows, got = _block(path, inside[i], ends[i], {n: p for (j, n), p in parts.items() if j == i})
        got["norms"] = sum(1 for r in rows if r["k"].startswith("n"))
        got["norm"] = next((r["d"]["title"] for r in rows if r["k"].startswith("n")), None)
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
    slides, sees, window = _reach(cfg, blocks, info)
    for i, (b, rows, near) in enumerate(zip(blocks, drawn, sees)):
        path = f"{blocks_name}.{i}"
        for r in rows:
            if r["k"] == "attn" and any(sees) and any(x["k"] == "core" for x in r["rows"]):
                label = r["rows"][0]["d"]
                label["sub"] = f"sees the last {_n(near)} tokens" if near else "sees all earlier tokens"
                label["kind"] += ", window" if near else ""
        key = json.dumps(rows, sort_keys=True).replace(f'"{path}.', '"#.') + str(_signature(b))
        groups.setdefault(key, {"idx": [], "rows": rows})["idx"].append(i)
    groups = [{"idx": g["idx"], "span": _span(g["idx"]), "rows": g["rows"]} for g in groups.values()]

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
    skipped = sorted({_last(n) for b in blocks for n, m in _parts(b) if _role(n, m) is None and _count(m)})
    hidden = _cfg(cfg, "hidden_size", "n_embd", "d_model")
    total = model.num_parameters() if hasattr(model, "num_parameters") else _count(model)
    part = lambda role: sum(_count(m) for b in blocks for n, m in _parts(b) if _role(n, m) == role)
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
        reach = "all earlier tokens"
    elif not far and not rest:
        reach = f"last {_n(near[0])} tokens"
    else:
        reach = ", ".join(([count(len(near), "sees", "see") + f" last {_n(near[0])}"] if near else []) + (
            [count(far, "sees", "see") + " all"] if far else []) + ([count(rest, "has", "have") + " no known attention"] if rest else []))
    wide = lambda x: x.get("width") if isinstance(x.get("width"), int) else None
    # K and V numbers per token; MLA keeps its one compressed vector and the part of K that RoPE turned
    packed = (_cfg(cfg, "kv_lora_rank") or 0) and cfg.kv_lora_rank + (_cfg(cfg, "qk_rope_head_dim") or 0)
    keeps = [0 if not x.get("kv") or x.get("reuse") is not None else packed if packed and x.get("attn") == "MLA" else x["kv"] * (x["head_dim"] + x["v_dim"]) for x in info]
    cached = sum(1 for k in keeps if k)
    cache = sum(k * (min(1000, window) if s else 1000) * 2 for k, s in zip(keeps, slides))
    cache_text = "none found" if not cache else _bytes(cache) + (f" in {cached} of {len(blocks)} blocks" if cached < len(blocks) else "")
    active = [b.pop("active") for b in stats]
    used = head_work = None
    if all(a is not None for a in active):
        head_work = math.prod(_io(head)) if head is not None and _io(head) else 0
        used = sum(active) + head_work
    # every new token is scored against each earlier one (Q·K), then mixes that many V vectors
    score = sum(2 * x["heads"] * x["head_dim"] * (min(1000, window) if s else 1000) for x, s in zip(info, slides) if x.get("heads"))
    longest = _cfg(cfg, "max_position_embeddings", "n_positions")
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
            ["Parts not drawn", ", ".join(skipped) or "none", None],
            ["lm_head", "same weights as embedding" if tied else "its own weights" if has_head else "none", None]],
        "Sizes": [
            num("Parameters", total, _big(total)),
            num("Blocks", len(blocks), str(len(blocks)) + (f", {len(groups)} different kinds" if len(groups) > 1 else "")),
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
    return {"name": name, "cls": type(model).__name__, "pre": pre, "post": post, "groups": groups, "n": len(blocks), "path": blocks_name, "skipped": skipped,
            "facts": facts, "blocks": stats, "memory": memory, "share": share, "shareText": [_big(v) for v in share], **repo}
