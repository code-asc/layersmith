"""A small web server on this computer only (127.0.0.1)."""
import dataclasses
import json
import os
import re
import secrets
import threading
import time
from collections import deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .loading import Stopped

DEFAULT_PORT = 8765
_running = {}


@contextmanager
def _with(values):
    """Set environment variables for a moment, then put everything back as it was."""
    before = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


_FLOATS = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}       # bytes for one weight
_WRITES = {None, "text-generation", "image-text-to-text", "any-to-any", "audio-text-to-text", "video-text-to-text"}
_EMBEDS = {"sentence-similarity", "feature-extraction"}      # text to numbers, to compare what it means
_PACKED = {"bitsandbytes", "4-bit", "8-bit", "awq", "gptq", "compressed-tensors"}


def _memory():
    """Memory of this computer in bytes, or None."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def _why_not(m, known, embeds=frozenset()):
    """Why a model from the search cannot be opened here, or None if it can. `embeds` are the kinds that can be an embedding model."""
    import transformers

    from .loading import _readers
    tags, kind, task = set(m.tags or []), (m.config or {}).get("model_type"), m.pipeline_tag
    kinds = dict(m.safetensors.parameters) if m.safetensors else {}
    if "gguf" in tags and not kinds:
        return "GGUF file for llama.cpp. Look for the original model."
    if "mlx" in tags:
        return "Version for Apple MLX. Look for the original model."
    if "onnx" in tags and not kinds and "pytorch" not in tags:
        return "ONNX version. Look for the original model."
    if tags & {"peft", "lora"}:
        return "An add-on (LoRA) for another model, not a whole model."
    if task not in _WRITES | _EMBEDS:
        return f"Made for {task.replace('-', ' ')}, not for writing or comparing text."
    embedding = task in _EMBEDS
    if embedding and (m.config or {}).get("auto_map") and not any(hasattr(transformers, c) for c in m.config.get("architectures") or []):
        return "Needs code of its own, which layersmith does not run."
    if tags & _PACKED or sum(n for k, n in kinds.items() if k not in _FLOATS) > 0.1 * sum(kinds.values()):
        return "Its weights are packed into fewer bits. Look for a 16-bit version."
    if kind in _readers() and "sentence-transformers" not in tags and not any(
            c.endswith("EncoderModel") for c in m.config.get("architectures") or []):
        return "Has a part that reads and a part that writes. Layersmith does not draw the two together."
    if embedding and kind in transformers.CONFIG_MAPPING and kind not in known | embeds:
        return f"Does not read text in a way that layersmith can draw ({kind})."
    if kind not in (known | embeds if embedding else known):
        return (f"Your version of transformers does not know this kind of model ({kind})." if kind else
                "Has no settings file that transformers can read.")
    return None


def _search(text, token=None):
    """Models on Hugging Face that match, the most downloaded first: those that can be opened, and a few that cannot, with the reason."""
    from huggingface_hub import HfApi

    from .loading import _encoders, _kinds, _readers
    known, embeds, room, found, other = set().union(*_kinds()), _kinds()[0] | _encoders() | _readers(), _memory(), [], []
    for m in HfApi().list_models(search=text, sort="downloads", limit=100, token=token,
                                 expand=["downloads", "gated", "safetensors", "tags", "config", "pipeline_tag"]):
        why = _why_not(m, known, embeds)
        if why:
            other.append({"name": m.id, "why": why})
            continue
        size = sum(n * _FLOATS.get(kind, 1) for kind, n in (m.safetensors.parameters if m.safetensors else {}).items())
        found.append({"name": m.id, "downloads": m.downloads or 0, "gated": bool(m.gated), "size": size or None, "large": bool(room and size > room)})
    plain = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())           # "gemma 3" should give gemma-3 before gemma-4
    for models in (found, other):
        models.sort(key=lambda m: plain(text) not in plain(m["name"]))
    return {"found": found[:8], "other": other[:max(0, min(4, 8 - len(found)))]}


def _name_in(text):
    """The model name in what was typed or pasted, which may be a link."""
    return re.sub(r"^(https?://)?(www\.)?(huggingface\.co|hf\.co)/([^/?#\s]+/[^/?#\s]+).*$", r"\4", text.strip())


def _hide(text, values):
    for v in sorted(filter(None, values), key=len, reverse=True):
        text = text.replace(v, "•••")
    return text


def _keyed(item):
    item.setdefault("key", secrets.token_hex(6))
    return item


def _files(repo):
    """What Hugging Face's folder holds of a model: (size in bytes, a function that deletes it), or None."""
    from huggingface_hub import CacheNotFound, constants, scan_cache_dir
    try:
        cache = scan_cache_dir(constants.HF_HUB_CACHE)
    except CacheNotFound:
        return None
    for r in cache.repos:
        if r.repo_type == "model" and r.repo_id == repo and r.revisions:
            # Hugging Face finds what to delete by commit alone, and two names of one model share their commits: give it only this one
            only = dataclasses.replace(cache, repos=frozenset({r}))
            return r.size_on_disk, only.delete_revisions(*[v.commit_hash for v in r.revisions]).execute
    return None


class _Job:
    """One model being added. It runs on its own, so a page can be closed or reloaded while a large model downloads."""

    def __init__(self, server, name):
        self.server, self.name, self.id, self.stop, self.note = server, name, secrets.token_hex(4), threading.Event(), ""
        self.state, self.step, self.done, self.total = "working", "start", None, None
        self.began, self.ended, self.recent, self.item, self.error, self.gated = time.monotonic(), None, deque(maxlen=400), None, None, False

    def tell(self, step, done=None, total=None):
        if self.stop.is_set():
            raise Stopped
        self.step, self.done, self.total = step, done, total
        now = time.monotonic()
        if step == "download" and done is not None and (not self.recent or now - self.recent[-1][0] > 0.1):
            self.recent.append((now, done))

    def run(self):
        s, given = self.server, dict(self.server.given)
        try:
            with _with(given):
                self.item = s.load(self.name, self.tell)
            s.data.append(_keyed(self.item))
            state = "done"
        except Stopped as e:
            state, self.note = "cancelled", e.note
        except Exception as e:
            why = _hide(str(e), given.values()).strip()       # hide before cutting, so half a token cannot be left
            self.error, self.gated, state = f"Could not add {self.name}. {type(e).__name__}: {why[:400]}", "HF_TOKEN" in why, "failed"
        self.ended, self.state = time.monotonic(), state

    def status(self):
        now, out = time.monotonic(), {"id": self.id, "name": self.name, "state": self.state, "step": self.step, "done": self.done, "total": self.total}
        out["seconds"] = round((self.ended or now) - self.began)
        recent = [(t, n) for t, n in list(self.recent) if now - t < 15]
        if self.state == "working" and self.step == "download" and len(recent) > 1 and now - recent[0][0] > 2:
            speed = (recent[-1][1] - recent[0][1]) / (now - recent[0][0])
            if speed > 0:
                out["speed"], out["left"] = round(speed), round((self.total - self.done) / speed)
        if self.state == "done":
            out["item"] = {k: v for k, v in self.item.items() if k != "repo"}
        if self.state == "cancelled":
            out["note"] = self.note
        if self.state == "failed":
            out["error"], out["token"] = self.error, self.gated
        return out


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _local(self):
        """Only answer pages opened on this computer, not other sites pointing here."""
        return self.headers.get("Host", "") in {f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}

    def _send(self, body, kind="text/html; charset=utf-8", status=200, **headers):
        body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        s, path = self.server, self.path.split("?")[0]
        if not self._local():
            self._send("Open this page as http://127.0.0.1", status=403)
        elif path == "/":
            self._send(s.render(s.data, s.start, s.token), X_Frame_Options="DENY")
        elif path == "/download":
            self._send(s.render(s.data, s.start, None), Content_Disposition='attachment; filename="layersmith.html"')
        else:
            self._send("Not found", status=404)

    def do_POST(self):
        s = self.server
        size = self.headers.get("Content-Length") or "0"
        raw = self.rfile.read(min(int(size), 10_000) if size.isdecimal() else 0)
        reply = lambda d, status=200: self._send(json.dumps(d, ensure_ascii=False), "application/json", status)
        if not self._local() or not secrets.compare_digest(self.headers.get("X-Layersmith", ""), s.token):
            return reply({"error": "This page is out of date. Reload it and try again."}, 403)
        if self.path == "/settings":
            return self._settings(raw, reply)
        if self.path == "/search":
            return self._find(raw, reply)
        if self.path in ("/files", "/remove"):
            return self._remove(raw, reply, self.path == "/remove")
        if self.path == "/cancel":
            if s.job and s.job.state == "working":
                s.job.stop.set()
            return reply({})
        if self.path == "/progress":
            job = s.job
            return reply({**(job.status() if job else {"state": "none"}), "models": len(s.data)})
        if self.path != "/add":
            return reply({"error": "Not found"}, 404)
        try:
            name = _name_in(str(json.loads(raw)["name"]))
        except (ValueError, KeyError, TypeError):
            return reply({"error": "Type a model name first."}, 400)
        if not re.fullmatch(r"\w[\w.-]*(/\w[\w.-]*)?", name):
            return reply({"error": "Use a Hugging Face name, like Qwen/Qwen3-0.6B."}, 400)
        with s.lock:
            if s.job and s.job.state == "working":
                return reply({"error": f"{s.job.name} is still loading. Add the next model when it is done."}, 409)
            job = s.job = _Job(s, name)
        threading.Thread(target=job.run, daemon=True).start()
        reply({"id": job.id, "name": name}, 202)

    def _find(self, raw, reply):
        try:
            text = _name_in(str(json.loads(raw)["text"]))[:100]
        except (ValueError, KeyError, TypeError):
            return reply({"error": "Type a model name first."}, 400)
        token = self.server.given.get("HF_TOKEN")
        try:
            reply(_search(text, token) if text else {"found": [], "other": []})
        except Exception:           # offline, or Hugging Face did not answer
            reply({"error": "Could not reach Hugging Face to search. You can still type a full name, like Qwen/Qwen3-0.6B."}, 502)

    def _remove(self, raw, reply, remove):
        """/files says how much of a model is on disk. /remove takes it off the page and, only if asked, deletes those files."""
        s = self.server
        try:
            ask = json.loads(raw)
            key, delete = str(ask["key"]), ask.get("files") is True
        except (ValueError, KeyError, TypeError, AttributeError):
            return reply({"error": "That could not be read. Try again."}, 400)
        with s.lock:
            item = next((m for m in s.data if m.get("key") == key), None)
            if not item:
                return reply({"gone": True, "size": None})
            kept = _files(item["repo"]) if item.get("repo") and (delete or not remove) else None
            if not remove:
                return reply({"size": kept and kept[0], "repo": item.get("repo")})
            if len(s.data) == 1:
                return reply({"error": "This is the only model here. Add another one before you remove it."}, 409)
            if delete and s.job and s.job.state == "working":
                return reply({"error": f"{s.job.name} is still loading. Delete files when it is done."}, 409)
            freed = 0
            if delete and kept:
                try:
                    kept[1]()
                except OSError as e:
                    return reply({"error": f"The files could not be deleted. {e}"}, 500)
                if _files(item["repo"]):
                    return reply({"error": "Not all files could be deleted. A program may still be using them."}, 500)
                freed = kept[0]
            s.data[:] = [m for m in s.data if m is not item]
        reply({"freed": freed})

    def _settings(self, raw, reply):
        """Keep, change or forget a variable. The answer only ever has names, never values."""
        s = self.server
        try:
            ask = json.loads(raw)
            name, value = ask.get("name"), ask.get("value")
        except (ValueError, AttributeError):
            return reply({"error": "That could not be read. Try again."}, 400)
        if name is not None:
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,99}", name):
                return reply({"error": "A name can only have letters, digits and _, like HF_TOKEN."}, 400)
            if value is None:
                s.given.pop(name, None)
            elif not isinstance(value, str) or not value.strip() or not value.strip().isprintable():
                return reply({"error": f"Type a value for {name}, on one line."}, 400)
            else:
                s.given[name] = value.strip()
        reply({"names": sorted(s.given), "token": bool(os.environ.get("HF_TOKEN"))})


def serve(data, start, render, load, port=None):
    """Start the server, or give the one on this port new models. Returns (server, address)."""
    data = [_keyed(m) for m in data]
    old = _running.get(DEFAULT_PORT if port is None else port)
    if old:
        old.data, old.start, old.load = data, start, load
        return old, f"http://127.0.0.1:{old.server_port}"
    server = None
    for p in [port] if port is not None else [*range(DEFAULT_PORT, DEFAULT_PORT + 20), 0]:
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), _Handler)
            break
        except OSError as e:
            if port is not None:
                raise OSError(f"Port {port} is already in use. Pick another one, or leave port out and a free one is chosen.") from e
    server.daemon_threads = True
    server.data, server.start, server.render, server.load = data, start, render, load
    server.job = None
    server.given = {}       # variables typed into the page: only in memory, gone when the server stops
    server.token, server.lock, server.key = secrets.token_urlsafe(24), threading.Lock(), DEFAULT_PORT if port is None else port
    _running[server.key] = server
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def stop(port=None):
    """Stop the local server on `port`, or all of them."""
    for key, s in list(_running.items()):
        if port is None or port in (key, s.server_port):
            s.shutdown()
            s.server_close()
            del _running[key]
