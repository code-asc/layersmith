"""Builds the live demo in docs/, which GitHub Pages serves. Llama and Gemma need HF_TOKEN.

    python tools/build_demo.py
"""
import copy
import json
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
.demo h1{margin:0;font-size:16px;color:#f0f0ee}.demo h1+p{margin-top:2px}.demo .what{flex:1 1 320px}
.more{max-width:820px;margin:0 auto;padding:26px 16px 90px;border-top:1px solid var(--line);line-height:1.55}.more h2{font-size:18px;margin:22px 0 6px}
.more code{font:13px ui-monospace,Menlo,monospace;background:var(--panel);padding:2px 6px;border-radius:5px}.more a{color:inherit}.more li{margin:4px 0}
</style>
"""

WHAT = ("layersmith is a free Python tool that draws how Hugging Face language models are built, side by side: attention, MLP, "
        "parameters and memory of every layer.")
# text under the drawing, for people who arrive from a search and for search engines, which cannot read the drawing
MORE = f"""<section class="more">
<h2>What is layersmith?</h2>
<p>{WHAT} It runs a model once on 4 tokens and draws the steps that really ran, so it also works for new models and for models you changed yourself.</p>
<p>Install it with <code>pip install layersmith</code>, then compare any models by name:</p>
<p><code>layersmith distilgpt2 Qwen/Qwen3-0.6B</code></p>
<h2>What you can see</h2>
<ul>
<li>What differs between two transformer models, such as Llama, Qwen, Gemma, Mistral, DeepSeek or GPT-2.</li>
<li>How attention heads share keys and values: multi-head (MHA), grouped-query (GQA), multi-query (MQA) and latent attention (MLA).</li>
<li>The number of parameters and the memory of every layer, block and model, in 32, 16, 8 or 4-bit.</li>
<li>Which blocks were pruned, and what a model needs to run, with its KV cache.</li>
</ul>
<p>It works in a notebook, in the browser, as a picture and from the command line.
<a href="{REPO}">Code and guide on GitHub</a> · <a href="https://pypi.org/project/layersmith/">layersmith on PyPI</a></p>
</section>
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


def write(name, models, title, about, heading, tip, view="all"):
    with tempfile.TemporaryDirectory() as folder:
        compare(models, save=Path(folder) / name)
        page = (Path(folder) / name).read_text(encoding="utf-8")
    links = "".join(f'<a href="{"./" if f == "index.html" else f}"{" aria-current=page" if f == name else ""}>{t}</a>' for f, t in PAGES.items())
    top = (f'<header class="demo"><a href="{REPO}"><img src="logo.svg" alt="layersmith"></a><nav aria-label="Examples">{links}</nav>'
           f'<div class="what"><h1>{heading}</h1><p>{tip}</p></div><a class="get" href="{REPO}#install">Use it on your own models</a></header>\n')
    url = SITE + ("" if name == "index.html" else name)
    meta = (f'<title>{title}</title>\n<meta name="description" content="{about}">\n<link rel="canonical" href="{url}">\n'
            f'<meta property="og:title" content="{title}">\n<meta property="og:description" content="{about}">\n<meta property="og:url" content="{url}">\n'
            f'<meta property="og:type" content="website">\n<meta property="og:image" content="{SITE}social-preview.png">\n<meta name="twitter:card" content="summary_large_image">\n')
    if name == "index.html":
        # shows Google Search Console that this site is ours; it has to stay
        meta += '<meta name="google-site-verification" content="XAvJQuakV_WRV6FM-NQkFBHFc8xRVMWlTI9DpC-JW-g" />\n'
        meta += '<script type="application/ld+json">' + json.dumps({
            "@context": "https://schema.org", "@type": "SoftwareApplication", "name": "layersmith", "description": WHAT, "url": SITE,
            "image": SITE + "social-preview.png", "applicationCategory": "DeveloperApplication", "operatingSystem": "Windows, macOS, Linux",
            "softwareRequirements": "Python 3.10 or newer", "license": "https://opensource.org/license/mit", "sameAs": [REPO, "https://pypi.org/project/layersmith/"],
            "downloadUrl": "https://pypi.org/project/layersmith/", "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"}}) + "</script>\n"
    for old, new in (("<title>layersmith</title>\n", meta), ("</head><body>\n", STYLE + "</head><body>\n" + top), ('<main id="main"></main>\n', '<main id="main"></main>\n' + MORE), ('"view": "all"', f'"view": "{view}"')):
        assert page.count(old) == 1, old
        page = page.replace(old, new)
    (DOCS / name).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    models = {name: AutoModelForCausalLM.from_pretrained(path, dtype="auto") for name, path in MODELS.items()}
    write("index.html", models, "layersmith: compare how Hugging Face language models are built",
          WHAT + " Try it in your browser.", "Compare how language models are built", "Click any step to see what it does, or drag a name to reorder.")
    qwen = models["Qwen3 0.6B"]
    write("pruning.html", {"Qwen3 0.6B": qwen, "Pruned": prune(qwen)}, "layersmith: see what pruning changed in a language model",
          "See which blocks of a language model were pruned: Qwen3 0.6B before and after, block by block, drawn by the Python tool layersmith.",
          "See what pruning changed", "Qwen3 0.6B before and after a made-up pruning. Click a bar to open that block.", view="blocks")
    (DOCS / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + "".join(
        f"  <url><loc>{SITE}{'' if f == 'index.html' else f}</loc></url>\n" for f in PAGES) + "</urlset>\n", encoding="utf-8")
