import html
import json
import sys
import threading
import webbrowser
from functools import partial
from pathlib import Path

import torch.nn as nn

from .export import _export
from .inspect import inspect_model
from .server import serve
from .source import _for_sharing

# read once, so a page that is open keeps working when the package is reinstalled
_PAGE = Path(__file__).with_name("page.html").read_text(encoding="utf-8")
_PARTS = {"all": "all", "attention": "attn", "mlp": "mlp"}
_PICTURES, _TABLES = (".png", ".svg", ".pdf"), (".json", ".csv", ".md")


def _render(data, start, token=None):
    js = lambda x: json.dumps(x, ensure_ascii=False).replace("<", "\\u003c")
    data = [{k: v for k, v in m.items() if k != "repo"} for m in data]        # full names stay out of pages that are shared
    if token is None and not start.get("code"):         # a saved page or a notebook: it can be sent to someone
        data = [m | {"code": _for_sharing(m.get("code"))} for m in data]
    return _PAGE.replace("__START__", js(start)).replace("__SERVER__", js(token)).replace("__DATA__", js(data))


def _load(name, tell=None, progress=False):
    return inspect_model(name, None, progress, tell)


def _in_notebook():
    try:
        from IPython import get_ipython
        return get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except Exception:
        return False


def compare(models, *, picture=False, localhost=False, port=None, part="all", block=0, sizes=False, params=True, bits=None,
            theme="auto", save=None, height=900, progress=False, code=False):
    """Draw the architecture of one or more Hugging Face models side by side.

    models     loaded models or Hugging Face names, as a list or as {"your name": model}
    picture    show a still picture
    localhost  open it in your browser from a small server on this computer
    port       port for localhost (default 8765, or the next free one)
    part       "all", "attention" or "mlp"
    block      which block to show first
    sizes      also show the size of the result after each step
    params     show the number of parameters of every layer and block, and the memory they take
    bits       work that memory out for 32, 16, 8 or 4-bit weights (default: the type they were loaded in)
    theme      "light", "dark" or "auto" (the page follows your system, a picture is light)
    save       also write a file: .png, .svg or .pdf for a picture, .html for the page,
               .json, .csv or .md for the numbers
    height     height of the notebook view in pixels
    progress   show a progress bar for each model
    code       the Code view always shows the code of transformers and PyTorch. Your own code, or code that came with a
               model, is only shown on localhost; code=True also puts it in notebooks and saved pages

    With neither picture nor localhost you get the interactive view under the notebook cell.
    """
    if picture and localhost:
        raise ValueError("Choose picture=True or localhost=True, not both.")
    if port is not None and not localhost:
        raise ValueError("port only works together with localhost=True.")
    if part not in _PARTS:
        raise ValueError('part must be "all", "attention" or "mlp".')
    if bits not in (None, 32, 16, 8, 4):
        raise ValueError("bits must be 32, 16, 8 or 4.")
    if theme not in ("auto", "light", "dark"):
        raise ValueError('theme must be "auto", "light" or "dark".')
    kind = Path(save).suffix.lower() if save else None
    if save and kind not in (*_PICTURES, *_TABLES, ".html"):
        raise ValueError("save must end in .png, .svg, .pdf, .html, .json, .csv or .md.")
    if isinstance(models, (nn.Module, str)):
        models = [models]
    pairs = list(models.items()) if isinstance(models, dict) else [(None, m) for m in models]
    if not pairs:
        raise ValueError("Give at least one model.")
    data = [inspect_model(m, name, progress) for name, m in pairs]
    start = {"view": _PARTS[part], "block": max(int(block), 0), "sizes": bool(sizes), "params": bool(params), "bits": bits, "code": bool(code), "theme": theme}

    notebook = _in_notebook()
    saved = [Path(save)] if save else []
    if save:
        saved[0].parent.mkdir(parents=True, exist_ok=True)
    if kind == ".html" or kind in _TABLES:
        saved[0].write_text(_render(data, start) if kind == ".html" else _export(data, kind), encoding="utf-8")
    if picture or kind in _PICTURES:
        from .picture import _figure, picture_bytes
        fig = _figure(data, start["view"], start["block"], start["sizes"], theme, start["params"], bits)
        if kind in _PICTURES:
            fig.savefig(save, dpi=200)
        elif not notebook:
            saved.append(Path("layersmith.png"))
            fig.savefig(saved[-1], dpi=200)
        if picture and notebook:
            from IPython.display import Image, display
            display(Image(data=picture_bytes(fig), width=int(fig.get_figwidth() * 100)))
    for path in saved:
        print(f"Saved {path.resolve()}")
    if picture or (save and not notebook and not localhost):
        return

    if notebook and not localhost:
        from IPython.display import display
        frame = (f'<iframe srcdoc="{html.escape(_render(data, start), quote=True)}" '
                 f'style="width:100%;height:{int(height)}px;border:0"></iframe>')
        display({"text/html": frame, "text/plain": "layersmith view"}, raw=True)
        return
    _, address = serve(data, start, _render, partial(_load, progress=progress), port)
    print(f"Open {address}")
    webbrowser.open(address)
    if not notebook and not hasattr(sys, "ps1"):      # a script would end and take the server with it
        print("Press Ctrl+C to stop.")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
