"""Downloads and opens a model, and says how far it is."""
import inspect
import re
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

_WEIGHTS = [r"model\.safetensors", r"model-\d+-of-\d+\.safetensors", r"pytorch_model\.bin", r"pytorch_model-\d+-of-\d+\.bin"]


def _need(name):
    """Build the model without weights, so a library it needs and that is missing is known before a large download."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    try:
        with torch.device("meta"):
            AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name))
    except ImportError as e:
        raise ImportError(f"{' '.join(str(e).split())} Nothing was downloaded yet.") from e
    except Exception:           # loading it for real gives the clear error
        pass


def _plan(name):
    """The files of a model and which are not here yet, for huggingface_hub 0.x."""
    from huggingface_hub import HfApi, try_to_load_from_cache
    return [SimpleNamespace(filename=f.rfilename, file_size=f.size, will_download=not isinstance(try_to_load_from_cache(name, f.rfilename), str))
            for f in HfApi().model_info(name, files_metadata=True).siblings]


def _fetch(name, tell):
    """Download the weight files, telling the bytes so far. What it cannot plan is left to transformers."""
    if Path(name).is_dir():
        return
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import tqdm
    counts = "dry_run" in inspect.signature(snapshot_download).parameters       # huggingface_hub 0.x does not count bytes for us
    try:
        plan = snapshot_download(name, dry_run=True, allow_patterns=["*.safetensors", "*.bin"]) if counts else _plan(name)
    except Exception:           # offline, no access, or an older huggingface_hub: transformers gives the clear error
        return
    files = next((found for kind in _WEIGHTS if (found := [f for f in plan if re.fullmatch(kind, f.filename)])), [])
    files = [f for f in files if f.will_download]
    total = sum(f.file_size or 0 for f in files)
    if not total:
        return
    _need(name)
    lock, bars = threading.Lock(), []
    tell("download", 0 if counts else None, total)
    if not counts:
        snapshot_download(name, allow_patterns=[f.filename for f in files])
        return

    class Bar(tqdm):
        def __init__(self, *args, **kwargs):
            self.bytes = 0
            if kwargs.get("unit") == "B":
                bars.append(self)
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            with lock:          # one bar counts what came in, another what is on disk: the furthest one is shown
                self.bytes += n or 0
                if self in bars:
                    tell("download", min(max(b.bytes for b in bars), total), total)
            return super().update(n)

        __hash__ = object.__hash__
        __eq__ = object.__eq__
    snapshot_download(name, allow_patterns=[f.filename for f in files], tqdm_class=Bar)
    tell("download", total, total)


@contextmanager
def _opening(tell):
    """Tell how many weights transformers has put in memory. Older versions do not say, then only the step is told."""
    tell("open")
    from transformers.utils import logging
    if not hasattr(logging, "set_tqdm_hook"):
        yield
        return
    mine, before = threading.get_ident(), None

    def hook(make, args, kwargs):
        bar = before(make, args, kwargs) if before else make(*args, **kwargs)
        if threading.get_ident() != mine or not args or not str(kwargs.get("desc", "")).startswith("Loading weights"):
            return bar

        def counted():
            total = len(args[0])
            for i, x in enumerate(bar):
                tell("open", i, total)
                yield x
        return counted()
    before = logging.set_tqdm_hook(hook)
    try:
        yield
    finally:
        logging.set_tqdm_hook(before)


def _download(name, tell=None):
    from transformers import AutoModelForCausalLM
    try:
        if tell is None:
            return AutoModelForCausalLM.from_pretrained(name, dtype="auto")
        _fetch(name, tell)
        with _opening(tell):
            return AutoModelForCausalLM.from_pretrained(name, dtype="auto")
    except OSError as e:
        if re.search(r"gated|private repo|\b40[13]\b|restricted", str(e), re.I):
            raise OSError(f"{name} could not be opened. Check the spelling. If the model is gated or private, ask for access on "
                          f"https://huggingface.co/{name}, then set the HF_TOKEN environment variable to your token "
                          "(or run: hf auth login) and try again.") from e
        raise
