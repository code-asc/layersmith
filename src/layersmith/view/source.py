"""Finds the real code of every layer in a block, and which of its lines ran."""
import ast
import inspect
import sys
import textwrap
from pathlib import Path

import torch
import torch.nn as nn


def _run(model, ids, use_cache=False):
    """Run the model on these tokens. Some encoders, such as DistilBERT in transformers 4, have no cache and refuse the option."""
    takes = inspect.signature(model.forward).parameters
    cache = {"use_cache": use_cache} if "use_cache" in takes or any(p.kind is p.VAR_KEYWORD for p in takes.values()) else {}
    return model(input_ids=ids, **cache)


class _Enough(Exception):
    pass


def _is_public(module):
    """Code that anyone can read online. Code of your own, or that came with a model, is not."""
    return module.split(".")[0] in ("torch", "transformers")


def _forward(m):
    """The forward that really runs, and True if it was put on this one layer instead of its class."""
    own = m.__dict__.get("forward")
    if own is not None and not hasattr(m, "_old_forward"):          # accelerate wraps forward, but the code stays the same
        own = inspect.unwrap(getattr(own, "__func__", own))
        if inspect.isfunction(own):
            return own, True
    return inspect.unwrap(type(m).forward), False


def _follow(model, blocks, wanted, files):
    """Runs 4 tokens and notes for each wanted block the lines that ran, and the functions that were called, by which layer."""
    seen, now, old = {i: (set(), {}) for i in wanted}, [None], sys.gettrace()
    home = getattr(blocks[0], "home", None)     # the model itself runs the parts of its blocks, one after the other: follow all of it
    seen[None] = set(), {}
    names = {i: {id(m): path for path, m in blocks[i].named_modules()} for i in wanted}

    def caller(frame):
        while frame is not None and now[0] is not None:
            path = names[now[0]].get(id(frame.f_locals.get("self")))
            if path is not None:
                return path
            frame = frame.f_back
        return ""

    def trace(frame, event, arg):
        code = frame.f_code
        name = code.co_filename
        if name not in files and "/transformers/integrations/" not in name.replace("\\", "/"):
            return None
        lines, calls = seen[now[0]]
        calls.setdefault((code, frame.f_globals.get("__name__")), set()).add(caller(frame))

        def line(frame, event, arg):
            if event == "line":
                lines.add((name, frame.f_lineno))
            return line
        return line

    def start(i):
        now[0] = i
        sys.settrace(trace)

    def stop(i):
        if home is not None:
            now[0] = None
            return
        sys.settrace(old)
        if i == max(wanted):
            raise _Enough
    handles = [home.register_forward_pre_hook(lambda m, a: start(None)), home.register_forward_hook(lambda m, a, o: sys.settrace(old))] if home else []
    for i in wanted:
        handles.append(blocks[i].register_forward_pre_hook(lambda m, a, i=i: start(i)))
        handles.append(blocks[i].register_forward_hook(lambda m, a, o, i=i: stop(i)))
    table = model.get_input_embeddings().weight
    training = [m for m in model.modules() if m.training]
    try:
        model.eval()
        with torch.no_grad():
            _run(model, torch.tensor([[11, 25, 7, 42]], device=table.device) % table.shape[0])
    except _Enough:
        pass
    finally:
        sys.settrace(old)
        for h in handles:
            h.remove()
        for m in training:
            m.training = True
    around = seen.pop(None)[0]
    for lines, _ in seen.values():
        lines |= around
    return seen


def _asleep(text, ran):
    """(lines that did not run, statements that ran, all statements), for the functions in this code. Lines count from 1."""
    quiet, awake, used, total = set(), set(), 0, 0
    plain = (ast.Pass, ast.Global, ast.Nonlocal, ast.Try, ast.Import, ast.ImportFrom)
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)

    def walk(body):
        nonlocal used, total
        for s in body:
            inner = [getattr(s, k, None) or [] for k in ("body", "orelse", "finalbody")]
            inner += [h.body for h in getattr(s, "handlers", [])] + [c.body for c in getattr(s, "cases", [])]
            inside = next((b for b in inner if b), None)
            last = max(s.lineno, inside[0].lineno - 1) if inside else s.end_lineno
            words = isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) or isinstance(s, ast.AnnAssign) and s.value is None
            if not words and not isinstance(s, plain):
                hit = any(n in ran for n in range(s.lineno, last + 1))
                used, total = used + hit, total + 1
                (awake if hit else quiet).update(range(s.lineno, last + 1))
            if isinstance(s, functions):
                function(s)
            elif not isinstance(s, ast.ClassDef):
                for b in inner:
                    walk(b)

    def function(f):
        if any(n in ran for n in range(f.body[0].lineno, f.end_lineno + 1)):
            walk(f.body)
        elif f.name != "__init__":              # that one ran when the model was made
            quiet.update(range(min([f.lineno, *(d.lineno for d in f.decorator_list)]), f.end_lineno + 1))

    for top in ast.parse(textwrap.dedent(text)).body:
        for f in top.body if isinstance(top, ast.ClassDef) else [top]:
            if isinstance(f, functions):
                function(f)
    # a comment, an empty line or an else between lines that did not run
    known = sorted(quiet | awake)
    between = {n for a, b in zip(known, known[1:]) if a in quiet and b in quiet for n in range(a + 1, b)}
    return sorted(quiet | between), used, total


def _piece(thing, title, module):
    """The code of one class, function or code object. text is None if Python cannot find it."""
    out = {"title": title, "public": _is_public(module), "text": None, "where": "", "first": 1}
    for x in (thing, getattr(thing, "forward", None)):      # a class from a notebook may only be found through its forward
        try:
            lines, first = inspect.getsourcelines(x)
            file = x.co_filename if inspect.iscode(x) else inspect.unwrap(x if inspect.isfunction(x) else x.forward).__code__.co_filename
        except (OSError, TypeError, AttributeError, IndexError):
            continue
        where = module.replace(".", "/") + ".py" if out["public"] else "your notebook" if "ipykernel" in file or file.startswith("<") else Path(file).name
        return out | {"text": textwrap.dedent("".join(lines)).rstrip("\n"), "where": where, "first": max(first, 1)}, file
    return out, None


def _on_its_own(code):
    """True for a function of a file, not a method or a function inside another one: those are part of something shown already."""
    try:
        return not inspect.getsourcelines(code)[0][0][:1].isspace()
    except (OSError, TypeError, IndexError):
        return False


def _read_code(model, blocks, firsts, roles):
    """{"pieces": the code, each once, "groups": for every kind of block, which pieces it uses and how}."""
    pieces, files, places, groups, alone = {}, {}, set(), [], set()

    def piece(key, thing, title, module):
        if key not in pieces:
            pieces[key], files[key] = _piece(thing, title, module)
        return key

    found, own = {}, set()
    for i in firsts:
        uses = found[i] = []                    # [key, section, path]
        for path, m in blocks[i].named_modules():
            cls = type(m)
            if not path and hasattr(m, "home"):         # there is no block to show, only the model that goes through its lists
                forward, _ = _forward(m.home)
                places.add(forward.__code__.co_filename)
                own.add(forward.__code__)
                uses.append([piece(f"home {id(forward.__code__)}", forward, f"{type(m.home).__name__}.forward", type(m.home).__module__), "block", ""])
                continue
            if isinstance(m, (nn.ModuleList, nn.ModuleDict, nn.Identity)):
                continue
            forward, replaced = _forward(m)
            places.add(forward.__code__.co_filename)
            role = next((r for n, r in roles[i].items() if path == n or path.startswith(n + ".")), "other")
            section = "block" if not path else "torch" if cls.__module__.startswith("torch.") else role
            if replaced:
                own.add(forward.__code__)
                uses.append([piece(f"own {id(forward.__code__)}", forward, f"{cls.__name__}.forward, replaced on this layer", forward.__module__ or ""),
                             section if section != "torch" else role, path])
            if section == "torch":
                if not replaced:
                    home = next(c for c in cls.__mro__ if "forward" in c.__dict__)
                    uses.append([piece(f"{home.__module__}.{home.__qualname__}.forward", forward, f"{home.__name__}.forward", home.__module__), section, path])
                continue
            home = next((c for c in cls.__mro__ if "forward" in c.__dict__), cls)
            for c in dict.fromkeys((cls, home)):            # a class can take its forward from the one it builds on
                if c is not nn.Module:
                    uses.append([piece(f"{c.__module__}.{c.__qualname__} {id(c)}", c, c.__name__, c.__module__), section, path])
    ran = _follow(model, blocks, firsts, places)
    for i in firsts:
        lines, calls = ran[i]
        parts = {}
        for key, section, path in found[i]:
            p = parts.setdefault(key, {"key": key, "section": section, "paths": []})
            if path in roles[i] and section != "torch":     # the attention or the MLP itself, even if the class is used elsewhere too
                p["section"] = section
            elif p["section"] != section and not any(x in roles[i] for x in p["paths"]):
                p["section"] = "other"
            p["paths"].append(path)
        for code, module in sorted(calls, key=lambda c: (c[0].co_filename, c[0].co_firstlineno)):
            if code in own or code.co_name.startswith("<") or not module or module.startswith("torch."):
                continue
            # taken from the run and not by its name, because a function can be wrapped in something else
            key = piece(f"{module}.{code.co_name} {code.co_firstlineno}", code, code.co_name, module)
            if key in alone or pieces[key]["text"] and _on_its_own(code):
                alone.add(key)
                parts.setdefault(key, {"key": key, "section": "functions", "paths": [], "by": sorted(calls[code, module])})
        out = []
        for key, p in parts.items():
            text, first, file = pieces[key]["text"], pieces[key]["first"], files[key]
            if text is None:
                out.append(p)
                continue
            here = {n - first + 1 for f, n in lines if f == file}
            size = text.count("\n") + 1
            quiet, used, total = _asleep(text, here)
            if any(1 <= n <= size for n in here) or key.startswith("own") or p["section"] == "block":
                out.append(p | {"quiet": quiet, "used": used, "total": total})
            elif not any(n in here for n in range(1, size + 1)) and "forward" not in text:
                out.append(p | {"quiet": [], "used": 0, "total": 0})      # it only builds on another class
        groups.append(out)
    used = {p["key"] for g in groups for p in g}
    names = {k: str(n) for n, k in enumerate(k for k in pieces if k in used)}
    return {"pieces": {names[k]: v for k, v in pieces.items() if k in names}, "groups": [[p | {"key": names[p["key"]]} for p in g] for g in groups]}


def _for_sharing(code):
    """The same without code that is not public, for pages that leave this computer."""
    return code and code | {"pieces": {k: v if v["public"] else v | {"text": None, "where": "", "kept": True} for k, v in code["pieces"].items()}}
