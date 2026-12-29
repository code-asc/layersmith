"""Writes the numbers to a file: .json with everything, .csv or .md with the stats table."""
import csv
import io
import json


def _rows(data):
    for section, facts in data[0]["facts"].items():
        for n, (label, *_) in enumerate(facts):
            yield section, label, [m["facts"][section][n][1] for m in data]


def _export(data, kind):
    names = [m["name"] for m in data]
    if kind == ".json":
        return json.dumps({"models": [{
            "name": m["name"], "class": m["cls"],
            "stats": {s: {label: {"text": text, "value": value} for label, text, value in facts} for s, facts in m["facts"].items()},
            "blocks": m["blocks"],
            "same_blocks": [g["idx"] for g in m["groups"]]} for m in data]}, ensure_ascii=False, indent=2)
    if kind == ".csv":
        out = io.StringIO()
        write = csv.writer(out, lineterminator="\n")
        write.writerow(["section", "name", *names])
        write.writerows([section, label, *values] for section, label, values in _rows(data))
        return out.getvalue()
    line = lambda cells: "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"
    out, last = [], None
    for section, label, values in _rows(data):
        if section != last:
            out += ["", f"## {section}", "", line(["", *names]), line(["---"] * (len(names) + 1))]
            last = section
        out.append(line([label, *values]))
    return "\n".join(out[1:]) + "\n"
