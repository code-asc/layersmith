"""Downloads and opens a model, and says how far it is."""
import ast
import importlib
import inspect
import json
import queue
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

_WEIGHTS = ["model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json"]       # in the order transformers looks


def _kinds():
    """The kinds of model this transformers version can load: text models, then models that also take pictures."""
    from transformers.models.auto import modeling_auto as auto
    return set(auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES), set(auto.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES)


def _encoders():
    """The kinds of model that read text without writing any, such as BERT. Embedding models are made from them."""
    from transformers.models.auto import modeling_auto as auto
    return set(auto.MODEL_FOR_MASKED_LM_MAPPING_NAMES)


def _readers():
    """The kinds of model with a part that reads and a part that writes, such as T5, if the part that reads can be loaded alone."""
    from transformers.models.auto import modeling_auto as auto
    return {k for k, c in auto.MODEL_FOR_TEXT_ENCODING_MAPPING_NAMES.items() if c.endswith("EncoderModel")} - set().union(*_kinds())


def _embeds(name, config):
    """Is this a model that turns text into numbers? Then it has no layer that picks the next token, and should not get an empty one."""
    from transformers.models.auto import modeling_auto as auto
    from transformers.utils import cached_file
    kind, encoders = config.model_type, _encoders()
    if kind in encoders and kind not in _kinds()[0]:
        return True
    plain = auto.MODEL_MAPPING_NAMES.get(kind)
    classes = config.architectures or []
    if kind in _readers() and any(c.endswith("EncoderModel") for c in classes):
        return True
    # an encoder that was trained further, to rank or to sort texts, has no layer for the next token either
    if kind in encoders and classes and not any(re.search(r"CausalLM|LMHead|MaskedLM|PreTraining|ConditionalGeneration", c) for c in classes):
        return True
    # the files of Bloom name the plain class too, but it writes text: its last layer shares the weights of the embedding
    if set(classes) & set([plain] if isinstance(plain, str) else plain or []) and not getattr(config, "tie_word_embeddings", True):
        return True
    # sentence-transformers puts this file in every model it saves
    return cached_file(name, "modules.json", _raise_exceptions_for_missing_entries=False, _raise_exceptions_for_connection_errors=False) is not None


class CannotDraw(ValueError):
    """Known before the weights are downloaded: the model needs Python code of its own, or it is not one that layersmith draws."""


@contextmanager
def _no_own_code(name):
    """Every load inside passes trust_remote_code=False, or transformers would ask in the terminal whether to run that code."""
    try:
        yield
    except ValueError as e:
        if "custom code" not in str(e):
            raise
        raise CannotDraw(f"{name} needs code of its own, which layersmith does not run. Load it yourself and pass the model.") from e


def _class_for(name):
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoModelForTextEncoding
    text, picture = _kinds()
    try:
        config = AutoConfig.from_pretrained(name, trust_remote_code=False)
        kind = config.model_type
        if kind not in picture - text and _embeds(name, config):
            return AutoModelForTextEncoding if kind in _readers() else AutoModel
        if kind in _readers():
            raise CannotDraw(f"{name} has a part that reads and a part that writes, and layersmith does not draw the two together. "
                             "To see the part that reads, load it with AutoModelForTextEncoding and pass the model.")
    except CannotDraw:
        raise
    except Exception:           # loading it gives the clear error
        return AutoModelForCausalLM
    return AutoModelForImageTextToText if kind in picture - text else AutoModelForCausalLM


def _forget_missing():
    """Let transformers notice libraries that were installed after Python started. Returns False if this version cannot.

    Version 5 keeps what it did not find in caches, which can be emptied. Its files that are already loaded skipped
    their "if is_timm_available(): import timm" lines, so the imports among those are run now.
    """
    from transformers.utils import import_utils
    if not hasattr(import_utils.is_timm_available, "cache_clear"):
        return False
    importlib.invalidate_caches()
    for f in list(vars(import_utils).values()):
        if hasattr(f, "cache_clear"):
            f.cache_clear()
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if not name.startswith("transformers.models.") or not file or not file.endswith(".py"):
            continue
        source = Path(file).read_text(encoding="utf-8")
        if not re.search(r"^if is_\w+_available\(\)", source, re.M):
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.If) and re.match(r"is_\w+_available\(\)", ast.unparse(node.test)):
                lines = [x for x in node.body if isinstance(x, (ast.Import, ast.ImportFrom)) and
                         any(getattr(module, (n.asname or n.name).split(".")[0], None) is None for n in x.names)]
                try:
                    if lines and eval(ast.unparse(node.test), vars(module)):
                        exec(compile(ast.Module(lines, []), file, "exec"), vars(module))
                except Exception:           # still missing, or not needed for this model
                    continue
    return True


def _look_again(make):
    """Run make(). If a library is missing, look for it once more: it may have been installed after Python started."""
    try:
        return make()
    except ImportError as e:
        first = " ".join(str(e).split())
        if not _forget_missing():
            raise ImportError(first) from e
    try:
        return make()
    except ImportError as e:
        why = " ".join(str(e).split())
        raise ImportError(re.sub(r" ?Please note that you may need to restart your runtime after installation\.", "", why) +
                          " Then add the model again.") from e
    except Exception as e:
        raise ImportError(f"{first} If you have just installed it, restart Python or the notebook kernel.") from e


def _open(name):
    """Load the model, but not one whose files do not fit: transformers fills what is missing with random numbers."""
    with _no_own_code(name):
        model, report = _class_for(name).from_pretrained(name, dtype="auto", output_loading_info=True, trust_remote_code=False)
    missing = sorted(k for k in report["missing_keys"] if re.search(r"\.\d+\.", k))      # a last layer may be new, a block may not
    if missing:
        raise ValueError(f"The files of {name} do not fit {type(model).__name__}: {len(missing)} weights of its blocks are missing, such as "
                         f"{missing[0]}. It probably needs its own code, which layersmith does not run. Load it yourself and pass the model.")
    return model


def _need(name):
    """Build the model without weights, so a library it needs and that is missing is known before a large download."""
    import torch
    from transformers import AutoConfig

    def build():
        with torch.device("meta"), _no_own_code(name):
            _class_for(name).from_config(AutoConfig.from_pretrained(name, trust_remote_code=False), trust_remote_code=False)
    try:
        _look_again(build)
    except ImportError as e:
        raise ImportError(f"{e} Nothing was downloaded yet.") from e
    except CannotDraw:
        raise
    except Exception:           # loading it for real gives the clear error
        pass


def _plan(name):
    """The files of a model and which are not here yet, for huggingface_hub 0.x."""
    from huggingface_hub import HfApi, try_to_load_from_cache
    return [SimpleNamespace(filename=f.rfilename, file_size=f.size, will_download=not isinstance(try_to_load_from_cache(name, f.rfilename), str))
            for f in HfApi().model_info(name, files_metadata=True).siblings]


class Stopped(BaseException):
    """Someone clicked Cancel. Not an Exception, so nothing on the way treats it as a failure and carries on."""
    note = ""


# Runs in a process of its own: the only way to stop a download at once without touching other downloads of this Python.
# It ends by itself when its parent goes away, because then its input closes.
_CHILD = """
import sys
sys.path[:] = sys.argv[1].split("\\n")
import json, os, threading, time
name, files, cache, counts = json.loads(sys.argv[2])
out, sys.stdout = sys.stdout, sys.stderr
def say(**x):
    out.write(json.dumps(x) + "\\n")
    out.flush()
def watch():
    sys.stdin.read()
    os._exit(1)
threading.Thread(target=watch, daemon=True).start()
try:
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import tqdm
    lock, bars, last = threading.Lock(), [], [0]
    class Bar(tqdm):
        def __init__(self, *args, **kwargs):
            self.bytes = 0
            if kwargs.get("unit") == "B":
                bars.append(self)
            super().__init__(*args, **{**kwargs, "disable": True})
        def update(self, n=1):
            with lock:      # one bar counts what came in, another what is on disk: the furthest one is shown
                self.bytes += n or 0
                if any(b is self for b in bars) and time.monotonic() - last[0] > 0.1:
                    last[0] = time.monotonic()
                    say(done=max(b.bytes for b in bars))
    more = {"tqdm_class": Bar} if counts else {}
    snapshot_download(name, allow_patterns=files, cache_dir=cache, **more)
    say(ok=True)
except BaseException as e:
    say(error=f"{type(e).__name__}: {e}")
out.flush()
os._exit(0)
"""


def _clear(paths, wait=0.7):
    """Delete unfinished files, except those that still change: another program is downloading the same model."""
    def state(p):
        try:
            return p.stat().st_size, p.stat().st_mtime_ns
        except OSError:
            return None
    old = {p: state(p) for p in paths}
    if old:
        time.sleep(wait)
    for p, was in old.items():
        if was and state(p) == was:
            try:
                p.unlink()
            except OSError:
                pass


def _pull(name, files, total, counts, tell):
    """Download these files in another process and tell how far it is. If tell raises, the download ends there."""
    from huggingface_hub import constants
    blobs = Path(constants.HF_HUB_CACHE) / ("models--" + name.replace("/", "--")) / "blobs"
    partial = lambda: set(blobs.glob("*.incomplete"))
    before, whole = partial(), lambda: {p for p in blobs.glob("*") if p.suffix != ".incomplete"}
    had, now = whole(), (0 if counts else None)
    tell("download", now, total)
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD, "\n".join(sys.path), json.dumps([name, files, str(constants.HF_HUB_CACHE), counts])],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    lines, end = queue.Queue(), {}

    def read():
        for line in child.stdout:
            lines.put(json.loads(line))
        lines.put(None)
    threading.Thread(target=read, daemon=True).start()
    try:
        while True:
            try:
                got = lines.get(timeout=0.25)
            except queue.Empty:
                got = {}
            if got is None:
                break
            end = got if "ok" in got or "error" in got else end
            now = min(max(got.get("done", 0), now), total) if counts else None
            tell("download", now, total)
    except BaseException as e:
        child.kill()
        child.wait()
        _clear(partial() - before)
        if isinstance(e, Stopped):
            e.note = "The unfinished download was deleted." + (
                " Files that were already complete are kept, so adding it again is faster." if whole() - had else "")
        raise
    finally:
        child.stdin.close()
        child.stdout.close() if child.poll() is not None else None
    child.wait()
    if "ok" not in end:
        raise OSError(end.get("error") or "The download ended before it was complete. Try again.")
    tell("download", total, total)


def _fetch(name, tell):
    """Download the weight files, telling the bytes so far. What it cannot plan is left to transformers."""
    if Path(name).is_dir():
        return
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.utils import tqdm

    class Quiet(tqdm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**kwargs, "disable": True})
    counts = "dry_run" in inspect.signature(snapshot_download).parameters       # huggingface_hub 0.x does not count bytes for us
    try:
        plan = snapshot_download(name, dry_run=True, allow_patterns=["*.safetensors", "*.bin", "*.index.json"], tqdm_class=Quiet) if counts else _plan(name)
        plan = {f.filename: f for f in plan}
        first = next(f for f in _WEIGHTS if f in plan)
        names = {first}
        if first.endswith(".json"):         # the index lists the files, whatever they are called
            names = set(json.loads(Path(hf_hub_download(name, first)).read_text(encoding="utf-8"))["weight_map"].values())
        files = [plan[f] for f in sorted(names) if plan[f].will_download]
    except Exception:           # offline, no access, or an older huggingface_hub: transformers gives the clear error
        return
    total = sum(f.file_size or 0 for f in files)
    if not total:
        return
    _need(name)
    _pull(name, [f.filename for f in files], total, counts, tell)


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
    try:
        if tell is None:
            return _look_again(lambda: _open(name))
        _fetch(name, tell)
        with _opening(tell):
            return _look_again(lambda: _open(name))
    except OSError as e:
        if re.search(r"gated|private repo|\b40[13]\b|restricted", str(e), re.I):
            raise OSError(f"{name} could not be opened. Check the spelling. If the model is gated or private, ask for access on "
                          f"https://huggingface.co/{name}, then set the HF_TOKEN environment variable to your token "
                          "(or run: hf auth login) and try again.") from e
        raise
