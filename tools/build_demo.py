"""Builds the live demo in docs/, which GitHub Pages serves. Llama and Gemma need HF_TOKEN.

    python tools/build_demo.py
"""
import copy
import tempfile
from pathlib import Path

from torch import nn
from transformers import AutoModelForCausalLM

from layersmith import compare

DOCS = Path(__file__).resolve().parent.parent / "docs"
SITE, REPO = "https://code-asc.github.io/layersmith/", "https://github.com/code-asc/layersmith"
MODELS = {"DistilGPT2": "distilgpt2", "Llama 3.2 1B": "meta-llama/Llama-3.2-1B",
          "Qwen3 0.6B": "Qwen/Qwen3-0.6B", "Gemma 3 270M": "google/gemma-3-270m"}
PAGES = {"index.html": "Four models", "pruning.html": "Before and after pruning"}
STYLE = """<style>
.demo{display:flex;flex-wrap:wrap;gap:8px 22px;align-items:center;padding:10px 16px;background:#15161d;color:#f0f0ee}
.demo img{height:44px;display:block}.demo nav{display:flex;flex-wrap:wrap;gap:6px}.demo a{color:inherit}
.demo nav a{text-decoration:none;padding:5px 11px;border-radius:7px}.demo nav a:hover{background:#ffffff1f}.demo nav a[aria-current]{background:#ffb55a;color:#15161d;font-weight:600}
.demo p{margin:0;flex:1 1 300px;color:#c9cad3}.demo .get{border:1px solid #ffffff59;border-radius:7px;padding:5px 12px;text-decoration:none}.demo .get:hover{background:#ffffff1f}
</style>
"""


def smaller(layer, rows=None, cols=None):
    weight = layer.weight[:rows, :cols].detach().clone()
    new = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype)
    new.weight = nn.Parameter(weight)
    return new


def prune(model, keep=2048):
    """Only for show: cuts the MLPs of blocks 8 to 15, and zeroes half of one MLP layer in blocks 18 to 23."""
    model = copy.deepcopy(model)
    for layer in model.model.layers[8:16]:
        mlp = layer.mlp
        mlp.gate_proj, mlp.up_proj = smaller(mlp.gate_proj, rows=keep), smaller(mlp.up_proj, rows=keep)
        mlp.down_proj = smaller(mlp.down_proj, cols=keep)
    for layer in model.model.layers[18:24]:
        weight = layer.mlp.up_proj.weight.data
        weight[weight.abs() < weight.abs().float().median()] = 0
    return model


def write(name, models, title, about, view="all"):
    with tempfile.TemporaryDirectory() as folder:
        compare(models, save=Path(folder) / name)
        page = (Path(folder) / name).read_text(encoding="utf-8")
    links = "".join(f'<a href="{"./" if f == "index.html" else f}"{" aria-current=page" if f == name else ""}>{t}</a>' for f, t in PAGES.items())
    top = (f'<header class="demo"><a href="{REPO}"><img src="logo.svg" alt="layersmith"></a><nav aria-label="Examples">{links}</nav>'
           f'<p>{about}</p><a class="get" href="{REPO}#install">Use it on your own models</a></header>\n')
    url = SITE + ("" if name == "index.html" else name)
    meta = (f'<title>{title}</title>\n<meta name="description" content="{about}">\n<link rel="canonical" href="{url}">\n'
            f'<meta property="og:title" content="{title}">\n<meta property="og:description" content="{about}">\n<meta property="og:url" content="{url}">\n'
            f'<meta property="og:type" content="website">\n<meta property="og:image" content="{SITE}social-preview.png">\n<meta name="twitter:card" content="summary_large_image">\n')
    for old, new in (("<title>layersmith</title>\n", meta), ("</head><body>\n", STYLE + "</head><body>\n" + top), ('"view": "all"', f'"view": "{view}"')):
        assert page.count(old) == 1, old
        page = page.replace(old, new)
    (DOCS / name).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    models = {name: AutoModelForCausalLM.from_pretrained(path, dtype="auto") for name, path in MODELS.items()}
    write("index.html", models, "layersmith: see how language models are built",
          "Four language models side by side. Click any step to see what it does, or drag a name to reorder.")
    qwen = models["Qwen3 0.6B"]
    write("pruning.html", {"Qwen3 0.6B": qwen, "Pruned": prune(qwen)}, "layersmith: before and after pruning",
          "Qwen3 0.6B before and after a made-up pruning. Click a bar to open that block.", view="blocks")
