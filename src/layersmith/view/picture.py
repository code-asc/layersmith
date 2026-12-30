"""Draws the comparison as a still picture with matplotlib. No browser needed."""
import io
from functools import lru_cache

from .inspect import _amount, _merge

COL, GAP, PAD, SIDE = 262, 26, 13, 20
THEMES = {      # ink, soft ink, lines, panels, highlight, highlight fill, background
    "light": ("#262626", "#5c5c5c", "#8a8a8a", "#f4f4f3", "#c84a21", "#faece7", "#ffffff"),
    "dark": ("#ececea", "#b0b0ab", "#85857f", "#262625", "#ef8159", "#43271d", "#1c1c1b")}

HEADS = {"light": ("#257de0", "#00b894"), "dark": ("#338ced", "#00a888")}       # Q heads, K and V heads


def _frames(s, room):
    """Where the frames of a head drawing go: columns in a frame, frame width and height, frames in a row, rows."""
    cols = min(s["each"], 8)
    w, h = cols * 11 + 6, 9 + -(-s["each"] // cols) * 11 + 5
    row = max(1, min(s["drawn"], int((room + 5) // (w + 5))))
    return cols, w, h, row, -(-s["drawn"] // row)


@lru_cache(maxsize=None)
def _width(text, size, bold, mono):
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    font = FontProperties(family="DejaVu Sans Mono" if mono else "DejaVu Sans", weight="bold" if bold else "normal")
    return TextPath((0, 0), text, size=size, prop=font).get_extents().width if text.strip() else 0


def _wrap(text, size, room, bold=False, mono=False):
    out = []
    for part in str(text).split("\n"):
        line = ""
        for word in part.split(" "):
            trial = f"{line} {word}".strip()
            if line and _width(trial, size, bold, mono) > room:
                out.append(line)
                line = word
            else:
                line = trial
        out.append(line)
    return [x for x in out if x]


def _lines(lists):
    """Line up several step lists; the order inside each list never changes."""
    keys = [x["k"] for x in lists[0]]
    for other in lists[1:]:
        keys = _merge(keys, [x["k"] for x in other])
    at, rows = [0] * len(lists), []
    for k in keys:
        cells = []
        for i, l in enumerate(lists):
            hit = at[i] < len(l) and l[at[i]]["k"] == k
            cells.append(l[at[i]] if hit else None)
            at[i] += hit
        rows.append((k, cells))
    return rows


def _plan(data, picks, part):
    rows = []

    def push(lists, zone, sec=None):
        rows.extend({"k": k, "zone": zone, "sec": sec, "cells": [c and c["d"] for c in cells]} for k, cells in _lines(lists))

    if part == "all":
        push([m["pre"] for m in data], "pre")
    for k, cells in _lines([m["groups"][p]["rows"] for m, p in zip(data, picks)]):
        if k in ("attn", "mlp"):
            if part in ("all", k):
                push([c["rows"] if c else [] for c in cells], "block", k)
        elif part == "all":
            rows.append({"k": k, "zone": "block", "sec": None, "cells": [c and c["d"] for c in cells]})
    if part == "all":
        push([m["post"] for m in data], "post")
    return rows


def _text(d):
    return ",".join((x["title"] + x["sub"]) if x else "" for x in d["pair"]) if d.get("pair") else (
        (d.get("title") or d.get("label") or d.get("op")) + (d.get("sub") or ""))


def _figure(data, part="all", block=0, sizes=False, theme="light", params=True, bits=None):
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, FancyBboxPatch

    INK, SOFT, LINE, PANEL, HI, HIBG, BACK = THEMES["dark" if theme == "dark" else "light"]
    Q, KV = HEADS["dark" if theme == "dark" else "light"]
    blocks = [min(block, m["n"] - 1) for m in data]
    picks = [next(i for i, g in enumerate(m["groups"]) if b in g["idx"]) for m, b in zip(data, blocks)]
    plan = _plan(data, picks, part)
    differs = lambda d, ref, c: len(data) > 1 and d is not ref and not (
        ref and ref["kind"] == d["kind"] and (data[c]["cls"] != data[0]["cls"] or _text(d) == _text(ref)))

    def held(x):
        return _amount(x, bits)

    def about(m, p):
        """The small lines under "× 16 blocks"."""
        g = m["groups"][p]
        return [(held(g) + (" in this block" if m["n"] > 1 else ""), 11, False, False, INK)] if params else []

    def lay(d, room):
        """The text lines of a box: (text, size, bold, mono, colour)."""
        out = [(t, 13, True, False, INK) for t in _wrap(d["title"], 13, room, bold=True)]
        out += [(t, 11.5, False, False, SOFT) for t in _wrap(d["sub"], 11.5, room)]
        if d.get("split") and d["split"]["text"]:
            out += [(d["split"]["text"], 13, True, False, INK), (d["split"]["why"], 11.5, False, False, SOFT)]
        if params and d.get("n"):
            out += [(t, 11, False, False, INK) for t in _wrap(held(d), 11, room)]
        if sizes and d.get("out"):
            for t in d["out"].replace(", K ", "\nK ").replace(", V ", "\nV ").split("\n"):
                out += [(x, 11, False, True, INK) for x in _wrap(t, 11, room, mono=True)]
        return out

    inner = COL - 2 * PAD
    half = (inner - 8) / 2
    tall = lambda ls: 16 + sum(size * 1.38 for _, size, *_ in ls)

    def heads_tall(d):
        if not d.get("split"):
            return 0
        _, _, h, _, rows = _frames(d["split"], inner - 12)
        return rows * (h + 5) + 24 + (16 if d["split"]["more"] else 0)

    def height(d):
        if d is None:
            return 0
        if d.get("label"):
            return 40 + (15 if d.get("sub") else 0) + (15 if params and d.get("n") else 0)
        if d.get("op"):
            return 41 + (10 if d["op"] == "×" else 0)
        if d.get("pair"):
            return 15 + max(tall(lay(x, half - 10)) for x in d["pair"] if x)
        return 15 + tall(lay(d, inner - 12)) + heads_tall(d)

    # vertical positions
    y, tops, spans, frame, last = 78 + 15 * params, [], {}, [None, None], None
    for r in plan:
        if r["zone"] == "block" and frame[0] is None:
            frame[0] = y + 7
            y += 62 + 15 * params
        if r["zone"] == "post" and last == "block":
            frame[1] = y + 8
            y += 15
        last = r["zone"]
        h = max(height(d) for d in r["cells"])
        tops.append((y, h))
        if r["sec"]:
            spans.setdefault(r["sec"], [y + 7, 0])[1] = y + h + 7
        y += h
    if frame[1] is None:
        frame[1] = y + 14
        y += 14
    W, H = 2 * SIDE + len(data) * COL + (len(data) - 1) * GAP, y + 32

    fig = Figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BACK)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    pt = 0.72

    def words(x, y, ls, align="center"):
        for text, size, bold, mono, color in ls:
            y += size * 1.38
            ax.text(x, y - size * 0.36, text, fontsize=size * pt, color=color, ha=align, va="baseline", zorder=5, parse_math=False,
                    family="DejaVu Sans Mono" if mono else "DejaVu Sans", weight="bold" if bold else "normal")

    def rect(x, y, w, h, fill, edge="none", dash=False, z=1, r=7):
        ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}", fc=fill,
                                    ec=edge, lw=1.0, ls=(0, (4, 3)) if dash else "-", zorder=z))

    def wire(x, y1, y2, tip=False):
        ax.plot([x, x], [y1, y2], color=LINE, lw=1.0, zorder=3, solid_capstyle="butt")
        if tip:
            ax.plot([x - 4, x, x + 4], [y2 - 5, y2 - 1, y2 - 5], color=LINE, lw=1.0, zorder=3)

    def heads(mid, y, s):
        """Every frame is one K, V head with the Q heads that use it."""
        cols, w, h, row, rows = _frames(s, inner - 12)
        for n in range(s["drawn"]):
            r, c = divmod(n, row)
            here = min(row, s["drawn"] - r * row)
            x0, y0 = mid - (here * (w + 5) - 5) / 2 + c * (w + 5), y + r * (h + 5)
            rect(x0, y0, w, h, BACK, LINE, z=5, r=3)
            rect(x0 + 3, y0 + 3, w - 6, 5, KV, z=6, r=2)
            for q in range(s["each"]):
                rect(x0 + 4 + q % cols * 11, y0 + 11 + q // cols * 11, 9, 9, Q, z=6, r=1.5)
        y += rows * (h + 5)
        if s["more"]:
            words(mid, y, [(s["more"], 11, False, False, SOFT)])
            y += 16
        rect(mid - 72, y + 6, 15, 5, KV, z=6, r=2)
        words(mid - 53, y, [("K, V head", 11, False, False, SOFT)], align="left")
        rect(mid + 15, y + 4, 9, 9, Q, z=6, r=1.5)
        words(mid + 28, y, [("Q head", 11, False, False, SOFT)], align="left")

    def box(x, y, w, h, d, hot):
        rect(x, y, w, h, HIBG if hot else BACK, HI if hot else LINE, z=4)
        ls = lay(d, w - (12 if w > 200 else 10))
        top = y + (h - tall(ls) - heads_tall(d)) / 2 + 7
        words(x + w / 2, top, ls)
        if d.get("split"):
            heads(x + w / 2, top + tall(ls) - 9, d["split"])

    for c, m in enumerate(data):
        x0 = SIDE + c * (COL + GAP)
        mid, left = x0 + COL / 2, x0 + PAD
        lane = (left + half / 2, left + inner - half / 2)
        name = _wrap(m["name"], 15, COL, bold=True)[0]
        words(mid, 18, [(name, 15, True, False, INK), (m["cls"], 11, False, False, SOFT)] + (
            [(f"{held(m['size'])} in {f'{bits}-bit' if bits else m['loaded']}", 11, False, False, INK)] if params else []))
        rect(x0, frame[0], COL, frame[1] - frame[0], "none", LINE, dash=True, z=1, r=9)
        for a, b in spans.values():
            rect(x0 + 5, a, COL - 10, b - a, PANEL, z=2)
        same = len(m["groups"][picks[c]]["idx"]) - 1
        note = f"Block {blocks[c]}, " + ("not like any other" if not same and m["n"] > 1 else "same as the other " + str(
            same) if same == m["n"] - 1 else f"same as {same} other" + "s" * (same > 1))
        words(mid, frame[0] + 10, [(f"× {m['n']} blocks" + (f", {len(set(m['same']))} different" if m.get("same") else ""), 13, True, False, INK)] + ([(note, 11, False, False, SOFT)] if m["n"] > 1 else []) + about(m, picks[c]))
        if part == "all":
            wire(mid, frame[0] - 7, frame[0] + 9)
            wire(mid, frame[1] - 8, frame[1] + 7)
        two = False
        for n, (r, (y, h)) in enumerate(zip(plan, tops)):
            d, ref = r["cells"][c], r["cells"][0]
            if d is None:
                for x in lane if two and r["sec"] == "mlp" else (mid,):
                    wire(x, y, y + h)
                continue
            two = bool(d.get("pair"))
            hot = differs(d, ref, c)
            if d.get("label"):
                wire(mid, y, y + 14)
                words(mid, y + 14, [(d["label"], 13, True, False, HI if hot else INK)] + (
                    [(d["sub"], 11, False, False, SOFT)] if d.get("sub") else []) + (
                    [(held(d), 11, False, False, INK)] if params and d.get("n") else []))
            elif d.get("op"):
                top = y
                if d["op"] == "×":
                    act = next((q["cells"][c] for q in plan[:n] if q["sec"] == "mlp" and q["k"] == "act"), None)
                    if act and act.get("pair"):
                        ax.plot([lane[0], lane[0], lane[1], lane[1]], [y, y + 10, y + 10, y], color=LINE, lw=1.0, zorder=3)
                    else:
                        wire(mid, y, y + 10)
                    top += 10
                wire(mid, top, top + 15, tip=True)
                cy = top + 28
                if y + h > cy + 13:
                    wire(mid, cy + 13, y + h)
                ax.add_patch(Circle((mid, cy), 12.5, fc=HIBG if hot else BACK, ec=HI if hot else LINE, lw=1.0, zorder=4))
                words(mid, cy - 11, [(d["op"], 14, True, False, INK)])
                extra = [(d["out"], 10.5, False, True, INK)] if sizes and d.get("out") else []
                words(mid + 21, cy - (16 if extra else 9), [(d["sub"], 11.5, False, False, SOFT)] + extra, align="left")
            elif d.get("pair"):
                for x, side in zip(lane, d["pair"]):
                    if side:
                        wire(x, y, y + 15, tip=True)
                        box(x - half / 2, y + 15, half, h - 15, side, hot)
                    else:
                        wire(x, y, y + h)
            else:
                if r["k"] != "embed":
                    wire(mid, y, y + 15, tip=True)
                box(left, y + 15, inner, h - 15, d, hot)
    if len(data) > 1:
        rect(SIDE, H - 20, 12, 12, HIBG, HI, z=4, r=2)
        words(SIDE + 19, H - 23, [(f"built differently from {data[0]['name']}", 11, False, False, SOFT)], align="left")
    return fig


def picture_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    return buf.getvalue()
