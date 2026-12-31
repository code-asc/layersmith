import json
import time
import urllib.error
import urllib.request

import pytest
import torch
import transformers as tf

import layersmith
from layersmith import compare, inspect_model
from layersmith.view.inspect import _merge

BASE = dict(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4)


def build(config):
    torch.manual_seed(0)
    return tf.AutoModelForCausalLM.from_config(config)


def llama(**more):
    return build(tf.LlamaConfig(**{**BASE, "num_key_value_heads": 2, **more}))


def steps(data, part, group=0):
    return [r["k"] for row in data["groups"][group]["rows"] if row["k"] == part for r in row["rows"]]


def outline(data):
    return [r["k"] for r in data["groups"][0]["rows"]]


def test_gpt2():
    d = inspect_model(build(tf.GPT2Config(vocab_size=500, n_embd=64, n_head=4, n_layer=2)))
    assert outline(d) == ["n1", "attn", "add1", "n3", "mlp", "add2"]
    assert steps(d, "attn") == ["label", "input", "qkv", "heads", "core", "join", "out"]
    assert steps(d, "mlp") == ["label", "input", "in", "act", "out"]


def test_qwen3_norm_after_split_and_olmo2_before():
    q = inspect_model(build(tf.Qwen3Config(**BASE, num_key_value_heads=2, head_dim=16)))
    o = inspect_model(build(tf.Olmo2Config(**BASE)))
    assert steps(q, "attn")[2:6] == ["qkv", "heads", "qknorm", "rope"]
    assert steps(o, "attn")[2:6] == ["qkv", "qknorm", "heads", "rope"]


def test_phi_gate_is_split_in_two():
    d = inspect_model(build(tf.Phi3Config(**BASE, num_key_value_heads=2, pad_token_id=0)))
    assert steps(d, "mlp") == ["label", "input", "in", "halves", "act", "mul", "out"]


def test_parallel_block_has_one_plus():
    d = inspect_model(build(tf.PhiConfig(**BASE)))
    assert outline(d) == ["n1", "attn", "mlp", "add2"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_very_large_numbers_do_not_hide_the_plus(dtype):
    m = llama().to(dtype)
    with torch.no_grad():
        m.model.layers[1].mlp.down_proj.weight[7] *= 30000
    assert len(inspect_model(m)["groups"]) == 1


def test_pruned_block_is_its_own_group():
    m = llama()
    mlp = m.model.layers[1].mlp
    for name, a, b in (("gate_proj", 64, 90), ("up_proj", 64, 90), ("down_proj", 90, 64)):
        setattr(mlp, name, torch.nn.Linear(a, b, bias=False))
    assert [g["idx"] for g in inspect_model(m)["groups"]] == [[0, 2], [1]]


def test_model_is_left_as_it_was():
    m = llama().train()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    inspect_model(m)
    assert m.training and all(torch.equal(v, before[k]) for k, v in m.state_dict().items())
    assert not any(x._forward_hooks or x._forward_pre_hooks for x in m.modules())


def test_merge_keeps_both_orders():
    a, b = list("abcd"), list("acbd")
    out = _merge(a, b)
    for want in (a, b):
        it = iter(out)
        assert all(x in it for x in want)


@pytest.mark.parametrize("ending", ["png", "svg", "pdf", "html"])
def test_save(tmp_path, ending):
    path = tmp_path / f"x.{ending}"
    compare({"A": llama(), "B": build(tf.GPT2Config(vocab_size=500, n_embd=64, n_head=4, n_layer=2))}, save=str(path))
    assert path.stat().st_size > 5000


def test_wrong_options():
    m = llama()
    for bad in (dict(picture=True, localhost=True), dict(port=9), dict(part="x"), dict(save="x.doc")):
        with pytest.raises(ValueError):
            compare(m, **bad)


@pytest.fixture
def site(tmp_path, monkeypatch):
    from importlib import import_module
    _compare, _server = import_module("layersmith.view.compare"), import_module("layersmith.view.server")
    llama().save_pretrained(tmp_path / "small")
    monkeypatch.chdir(tmp_path)
    data = [inspect_model(llama(), "first")]
    server, url = _server.serve(data, {"view": "all", "block": 0, "sizes": False}, _compare._render, _compare._load)
    yield server, url
    layersmith.stop()


def call(url, body=None, **headers):
    req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def add(url, name, key):
    """Add a model and wait for it, as the page does."""
    status, answer = call(url + "/add", {"name": name}, **key)
    assert status == 202 and json.loads(answer)["name"] == name
    for _ in range(600):
        now = json.loads(call(url + "/progress", {}, **key)[1])
        if now["state"] != "working":
            return now
        time.sleep(0.05)
    raise AssertionError("still loading")


def test_server(site):
    server, url = site
    assert server.server_address[0] == "127.0.0.1"
    status, page = call(url)
    assert status == 200 and server.token in page
    assert server.token not in call(url + "/download")[1]
    assert call(url, Host="evil.example")[0] == 403
    assert call(url + "/add", {"name": "small"})[0] == 403                      # no key
    key = {"X-Layersmith": server.token}
    assert call(url + "/add", {"name": "../x"}, **key)[0] == 400
    assert call(url + "/progress", {})[0] == 403 and json.loads(call(url + "/progress", {}, **key)[1]) == {"state": "none", "models": 1}
    now = add(url, "small", key)
    assert now["state"] == "done" and now["item"]["name"] == "small" and now["models"] == 2
    assert len(server.data) == 2


def test_busy_port_is_explained(site):
    from layersmith.view import server as _server
    server, _ = site
    port = server.server_port
    _server._running.clear()
    with pytest.raises(OSError, match="already in use"):
        _server.serve([], {}, None, None, port)
    _server._running[server.key] = server


# ---- designs and weights that used to be read wrongly
def test_class_names_do_not_mislead():
    d = inspect_model(build(tf.GptOssConfig(**BASE, num_key_value_heads=2, head_dim=16, num_local_experts=4, num_experts_per_tok=2)))
    assert outline(d) == ["n1", "attn", "add1", "n3", "mlp", "add2"]           # "GptOssMLP" contains "ssm"
    assert steps(d, "mlp") == ["label", "input", "router", "experts"]


@pytest.mark.parametrize("value", [0.0, float("nan")])
@pytest.mark.parametrize("part", ["self_attn.o_proj", "mlp.down_proj"])
def test_dead_or_broken_weights_keep_the_order(part, value):
    m = llama()
    m.model.layers[1].get_submodule(part).weight.data.fill_(value)
    d = inspect_model(m)
    assert len(d["groups"]) == 1
    assert d["groups"][0]["rows"][2]["d"]["sub"] == "add to token"
    json.dumps(d, allow_nan=False)


def test_small_vocabulary():
    assert inspect_model(llama(vocab_size=10))["n"] == 3


def fact(data, section, label):
    return next(tuple(r[1:]) for r in data["facts"][section] if r[0] == label)


def test_alibi_and_window_are_reported():
    mpt = inspect_model(build(tf.MptConfig(vocab_size=500, d_model=64, n_heads=4, n_layers=2)))
    assert fact(mpt, "How it is built", "Position")[0] == "ALiBi"
    mistral = inspect_model(build(tf.MistralConfig(**BASE, num_key_value_heads=2, sliding_window=64)))
    assert fact(mistral, "How it is built", "Attention reach")[0] == "last 64 tokens"


def test_not_a_language_model():
    with pytest.raises(TypeError, match="not a Hugging Face language model"):
        inspect_model(torch.nn.Linear(2, 2))
    with pytest.raises(ValueError, match="meta device"):
        inspect_model(llama().to("meta"))


# ---- numbers
def test_block_numbers():
    m = llama()
    m.model.layers[2].mlp.up_proj.weight.data[:64] = 0
    d = inspect_model(m)
    b = d["blocks"]
    assert [x["attn"] + x["mlp"] + x["other"] for x in b] == [sum(p.numel() for p in l.parameters()) for l in m.model.layers]
    assert b[0]["zeros"] == 0 and b[2]["zeros"] == pytest.approx(64 * 64 / sum(p.numel() for p in m.model.layers[2].parameters()))
    assert all(x["move"] > 0 and x["rms"] > 0 for x in b)


def test_work_for_one_token():
    # attention 64·64·2 + 64·32·2, MLP 3·64·128, three blocks, and the head
    d = inspect_model(llama())
    assert fact(d, "Work for one new token", "Multiply-adds in the layers")[1] == 3 * (12288 + 24576) + 64 * 500
    assert fact(d, "Work for one new token", "Multiply-adds in attention scores, 1,000 tokens")[1] == 3 * 2 * 64 * 1000


def test_only_the_chosen_experts_count_as_work():
    config = tf.MixtralConfig(**BASE, num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=1)
    work = fact(inspect_model(build(config)), "Work for one new token", "Multiply-adds in the layers")[1]
    assert work == 3 * (12288 + 24576 + 64 * 4) + 64 * 500


def test_nan_is_reported():
    m = llama()
    m.model.layers[0].mlp.up_proj.weight.data[0, :3] = float("nan")
    assert fact(inspect_model(m), "Weight check", "NaN or infinite weights") == ("3", 3)


# ---- files, colours, names
def test_tables(tmp_path):
    models = {"A|1": llama(), "B": llama(num_hidden_layers=2)}
    for ending in ("json", "csv", "md"):
        compare(models, save=tmp_path / "new" / f"x.{ending}")
    read = lambda e: (tmp_path / "new" / f"x.{e}").read_text(encoding="utf-8")
    got = json.loads(read("json"))["models"]
    assert [m["stats"]["Sizes"]["Blocks"]["value"] for m in got] == [3, 2] and len(got[0]["blocks"]) == 3
    assert "Sizes,Blocks,3,2" in read("csv").splitlines()
    assert "| Blocks | 3 | 2 |" in read("md") and "A\\|1" in read("md")


def test_dark_picture():
    from layersmith.view.picture import _figure
    data = [inspect_model(llama())]
    assert _figure(data).get_facecolor()[0] == 1 and _figure(data, theme="dark").get_facecolor()[0] < 0.2
    with pytest.raises(ValueError, match="theme"):
        compare(llama(), theme="blue")


def test_names_cannot_break_the_page(tmp_path):
    compare({"<!--<script>": llama(), " ": llama()}, save=tmp_path / "x.html")
    assert "<!--<script>" not in (tmp_path / "x.html").read_text(encoding="utf-8")
    compare({" ": llama()}, save=tmp_path / "x.png")


def test_gated_model_mentions_the_token(monkeypatch):
    def refuse(*a, **k):
        raise OSError("You are trying to access a gated repo.")
    monkeypatch.setattr(tf.AutoModelForCausalLM, "from_pretrained", refuse)
    with pytest.raises(OSError, match="HF_TOKEN"):
        inspect_model("some/model")


def test_command_line(tmp_path, monkeypatch, capsys):
    from layersmith.__main__ import main
    llama().save_pretrained(tmp_path / "small")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["layersmith", "small", "--part", "mlp", "--block", "1", "--save", "x.md"])
    main()
    assert "| Blocks | 3 |" in (tmp_path / "x.md").read_text(encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["layersmith", "small", "--port", "9", "--save", "x.md"])
    with pytest.raises(SystemExit):
        main()


# ---- what each block sees and keeps
SMALL = dict(num_key_value_heads=2, head_dim=16)
DEEPSEEK = dict(n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, n_shared_experts=1, first_k_dense_replace=1, n_group=1,
                topk_group=1, kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=24, num_key_value_heads=4)
NEO = dict(vocab_size=500, hidden_size=64, num_layers=2, num_heads=4, attention_types=[[["global", "local"], 1]], window_size=32)


@pytest.mark.parametrize("config", [
    lambda: tf.LlamaConfig(**BASE, num_key_value_heads=2), lambda: tf.Gemma3TextConfig(**BASE, **SMALL),
    lambda: tf.DeepseekV3Config(**BASE, **DEEPSEEK), lambda: tf.DeepseekV2Config(**BASE, **DEEPSEEK), lambda: tf.GPTNeoConfig(**NEO)])
def test_kv_cache_is_the_size_transformers_keeps(config):
    m = build(config()).eval()
    if tf.__version__.startswith("4.") and "Deepseek" in type(m).__name__:
        pytest.skip("transformers 4 stores full K and V for MLA, as the README says")
    with torch.no_grad():
        kept = m(input_ids=torch.tensor([[1, 2, 3, 4]]), use_cache=True).past_key_values
    real = sum(l.keys.numel() + l.values.numel() for l in kept.layers)
    assert sum(k for k, _ in inspect_model(m)["memory"]["kv"]) * 4 == real


def reach(model):
    return fact(inspect_model(model), "How it is built", "Attention reach")[0]


def test_reach_of_mixed_blocks():
    assert reach(build(tf.GPTNeoConfig(**NEO))) == "1 block sees last 32, 1 block sees all"
    mixed = build(tf.RecurrentGemmaConfig(**BASE, lru_width=64, attention_window_size=32))
    # transformers 4 ignores the window when it reads a whole text at once: a change in the first of 60 tokens reaches the last one
    sees = "all" if tf.__version__.startswith("4.") else "last 32"
    assert reach(mixed) == f"1 block sees {sees}, 2 blocks have no known attention"
    assert fact(inspect_model(mixed), "Memory", "KV cache for 1,000 tokens, 16-bit")[0].endswith("in 1 of 3 blocks")


def test_reach_after_deleting_a_block_is_what_really_runs():
    kinds = ["sliding_attention", "full_attention", "full_attention"]
    m = build(tf.Gemma3TextConfig(**BASE, **SMALL, sliding_window=4, layer_types=kinds)).eval()
    del m.model.layers[0]
    old = tf.__version__.startswith("4.")           # there a block keeps its own kind
    assert reach(m) == ("all earlier tokens" if old else "1 block sees last 4, 1 block sees all")
    # the block now in place 0 was a full one, but transformers 5 gives it the short mask of that place
    del m.model.layers[1]
    ids = torch.arange(1, 13)[None]
    other = ids.clone()
    other[0, 0] = 99
    with torch.no_grad():
        assert torch.allclose(m(input_ids=ids).logits[0, -1], m(input_ids=other).logits[0, -1]) != old


def test_dbrx_wrapper_is_opened():
    from transformers.models.dbrx.configuration_dbrx import DbrxAttentionConfig, DbrxFFNConfig
    attention = DbrxAttentionConfig(kv_n_heads=2, clip_qkv=8)
    attention.rope_theta = 1e4
    d = inspect_model(build(tf.DbrxConfig(vocab_size=500, d_model=64, n_heads=4, n_layers=2, attn_config=attention,
                                          ffn_config=DbrxFFNConfig(ffn_hidden_size=128, moe_num_experts=4, moe_top_k=2))))
    assert outline(d) == ["n1", "attn", "add1", "n3", "mlp", "add2"]
    assert fact(d, "How it is built", "K, V sharing")[0] == "GQA" and fact(d, "Sizes", "MLP inner size")[1] == 128
    assert d["blocks"][0]["attn"] > 0 and fact(d, "Work for one new token", "Multiply-adds in the layers")[1]


def test_open_page_survives_a_reinstall(site, monkeypatch):
    from pathlib import Path

    def gone(*a, **k):
        raise FileNotFoundError("the package was replaced")
    monkeypatch.setattr(Path, "read_text", gone)
    status, page = call(site[1])
    assert status == 200 and 'id="brand"' in page


def test_progress_bar_is_off_unless_asked(tmp_path, capfd):
    compare({"First": llama(), "Second": llama()}, save=tmp_path / "x.md")
    assert "%|" not in capfd.readouterr().err
    compare({"First": llama(), "Second": llama()}, save=tmp_path / "x.md", progress=True)
    err = capfd.readouterr().err
    assert "First: 100%|" in err and "Second: 100%|" in err and "done" in err


def test_progress_does_not_change_the_result():
    m = llama()
    assert inspect_model(m) == inspect_model(m, progress=True)
    with pytest.raises(RuntimeError, match="could not run"):
        m.model.layers[1].mlp.down_proj = torch.nn.Linear(5, 5)
        inspect_model(m, progress=True)


def test_bar_that_redraws_every_time_leaves_the_model_alone(monkeypatch):
    from functools import partial
    from importlib import import_module
    module = import_module("layersmith.view.inspect")
    m = llama()
    plain = inspect_model(m)
    # update() then returns True, which a hook must not pass on as the block's output
    monkeypatch.setattr(module, "tqdm", partial(module.tqdm, mininterval=0, miniters=0))
    assert inspect_model(m, progress=True) == plain


# ---- variables typed into the page
def test_settings_are_used_only_while_a_model_loads(site, monkeypatch):
    import os
    from huggingface_hub import get_token
    server, url = site
    key = {"X-Layersmith": server.token}
    monkeypatch.setenv("HF_TOKEN", "hf_from_the_environment")
    monkeypatch.delenv("MY_SETTING", raising=False)
    seen, load = [], server.load

    def spy(name, tell):
        seen.append((get_token(), os.environ.get("MY_SETTING")))
        return load(name, tell)
    server.load = spy
    assert call(url + "/settings", {"name": "HF_TOKEN", "value": "x"})[0] == 403                    # no key
    for name, value in (("HF_TOKEN", " hf_typed_in_the_page "), ("MY_SETTING", "yes")):
        status, answer = call(url + "/settings", {"name": name, "value": value}, **key)
        assert status == 200 and value.strip() not in answer
    assert json.loads(answer) == {"names": ["HF_TOKEN", "MY_SETTING"], "token": True}
    assert os.environ["HF_TOKEN"] == "hf_from_the_environment"
    assert add(url, "small", key)["state"] == "done"
    assert seen == [("hf_typed_in_the_page", "yes")]
    assert os.environ["HF_TOKEN"] == "hf_from_the_environment" and "MY_SETTING" not in os.environ
    for page in ("", "/download"):
        assert "hf_typed_in_the_page" not in call(url + page)[1]
    assert json.loads(call(url + "/settings", {"name": "HF_TOKEN", "value": None}, **key)[1])["names"] == ["MY_SETTING"]
    assert add(url, "small", key)["state"] == "done"
    assert seen[1] == ("hf_from_the_environment", "yes")


def test_errors_never_show_a_typed_value(site, monkeypatch):
    import os
    server, url = site
    key = {"X-Layersmith": server.token}
    monkeypatch.delenv("HF_TOKEN", raising=False)
    secret = "hf_" + "s3cret" * 6

    def fail(name, tell):
        raise OSError("x" * 390 + f" bad {os.environ['HF_TOKEN']}, set HF_TOKEN")
    server.load = fail
    call(url + "/settings", {"name": "HF_TOKEN", "value": secret}, **key)
    now = add(url, "small", key)
    answer = json.dumps(now)
    assert now["state"] == "failed" and now["token"] and "hf_" not in answer and "s3cret" not in answer
    assert "HF_TOKEN" not in os.environ


def test_settings_refuse_nonsense(site):
    server, url = site
    key = {"X-Layersmith": server.token}
    for bad in ({"name": "A=B", "value": "x"}, {"name": "", "value": "x"}, {"name": "A", "value": " "}, {"name": "A", "value": "x\ny"},
                {"name": 3, "value": "x"}, {"name": "A", "value": 3}, [1]):
        assert call(url + "/settings", bad, **key)[0] == 400
    assert server.given == {}


def test_settings_are_gone_after_stop(site):
    from layersmith.view import server as _server
    server, url = site
    call(url + "/settings", {"name": "MY_SETTING", "value": "yes"}, **{"X-Layersmith": server.token})
    layersmith.stop()
    again, _ = _server.serve(server.data, server.start, server.render, server.load)
    assert again.given == {}


# ---- searching Hugging Face
def hub_model(name, tags=(), gated=False, type="llama", task="text-generation", **kinds):
    from types import SimpleNamespace as N
    return N(id=name, downloads=5, gated=gated, tags=list(tags), config=type and {"model_type": type}, pipeline_tag=task,
             safetensors=N(parameters=kinds, total=sum(kinds.values())) if kinds else None)


def test_search(site, monkeypatch):
    import huggingface_hub
    from layersmith.view import server as _server
    server, url = site
    key, asked = {"X-Layersmith": server.token}, []
    good = [hub_model("a/small", ["custom_code"], BF16=1000), hub_model("a/huge", gated="manual", F32=10**6),
            hub_model("a/pictures", type="llava", task="image-text-to-text"), hub_model("a/untagged", task=None)]
    bad = [hub_model("b/gguf", ["gguf"], type=None), hub_model("b/mlx", ["mlx"]), hub_model("b/lora", ["peft"]), hub_model("b/speech", type="whisper", task="automatic-speech-recognition"),
           hub_model("b/eight", BF16=10, F8_E4M3=90), hub_model("b/new", type="not_in_transformers"), hub_model("b/bare", type=None), hub_model("b/onnx", ["onnx"])]
    listed = []

    def models(self, **how):
        asked.append(how)
        return iter(listed)
    monkeypatch.setattr(huggingface_hub.HfApi, "list_models", models)
    monkeypatch.setattr(_server, "_memory", lambda: 10**6)
    find = lambda text: json.loads(call(url + "/search", {"text": text}, **key)[1])
    assert call(url + "/search", {"text": "a"})[0] == 403
    call(url + "/settings", {"name": "HF_TOKEN", "value": "hf_mine"}, **key)
    listed[:] = bad[:2] + good
    got = find(" a ")
    assert asked[0]["search"] == "a" and asked[0]["token"] == "hf_mine" and "hf_mine" not in json.dumps(got)
    assert [m["name"] for m in got["found"]] == ["a/small", "a/huge", "a/pictures", "a/untagged"] and [m["name"] for m in got["other"]] == ["b/gguf", "b/mlx"]
    assert [(m["size"], m["large"], m["gated"]) for m in got["found"][:3]] == [(2000, False, False), (4 * 10**6, True, True), (None, False, False)]
    whys = []
    for m in bad:
        listed[:] = [m]
        got = find("b")
        assert got["found"] == []
        whys.append(got["other"][0]["why"])
    assert len(set(whys)) == 8 and "not_in_transformers" in whys[5] and "speech" in whys[3]
    listed[:] = good * 3 + bad
    assert len(find("a")["found"]) == 8 and find("a")["other"] == []
    listed[:] = [hub_model("x/gemma-4-b"), hub_model("x/gemma-3-b"), hub_model("x/gemma3")]
    assert [m["name"] for m in find("Gemma 3")["found"]] == ["x/gemma-3-b", "x/gemma3", "x/gemma-4-b"]
    for link in ("https://huggingface.co/google/gemma-3n-E4B-it", "huggingface.co/google/gemma-3n-E4B-it/tree/main?x=1", "https://hf.co/google/gemma-3n-E4B-it#use"):
        find(link)
        assert asked[-1]["search"] == "google/gemma-3n-E4B-it"


def test_search_finds_embedding_models(site, monkeypatch):
    import huggingface_hub
    listed = [hub_model("a/minilm", ["onnx"], type="bert", task="sentence-similarity", F32=1000, I64=1), hub_model("a/mpnet", type="mpnet", task="feature-extraction"),
              hub_model("a/qwen", type="qwen3", task="feature-extraction"), hub_model("a/bin", ["onnx", "pytorch"], type="xlm-roberta", task="sentence-similarity"),
              hub_model("b/sound", type="wavlm", task="feature-extraction"), hub_model("b/onnx", ["onnx"], type="bert", task="feature-extraction"),
              hub_model("b/fill", type="bert", task="fill-mask")]
    monkeypatch.setattr(huggingface_hub.HfApi, "list_models", lambda self, **how: iter(listed))
    got = json.loads(call(site[1] + "/search", {"text": "x"}, **{"X-Layersmith": site[0].token})[1])
    assert [m["name"] for m in got["found"]] == ["a/minilm", "a/mpnet", "a/qwen", "a/bin"]
    assert {m["name"] for m in got["other"]} == {"b/sound", "b/onnx", "b/fill"}
    why = {m["name"]: m["why"] for m in got["other"]}
    assert "does not know" not in why["b/sound"]        # transformers knows it, but it is not for text
    own = hub_model("b/own", type="bert", task="feature-extraction", F32=10)
    own.config.update(architectures=["JinaBertForMaskedLM"], auto_map={"AutoModel": "x"})
    listed[:] = [hub_model("a/both", ["gguf"], type="bert", task="feature-extraction", F32=10), own]
    got = json.loads(call(site[1] + "/search", {"text": "x"}, **{"X-Layersmith": site[0].token})[1])
    assert [m["name"] for m in got["found"]] == ["a/both"] and "code of its own" in got["other"][0]["why"]


def test_search_finds_the_reading_part_of_t5(site, monkeypatch):
    import huggingface_hub
    t5 = lambda name, cls, tags=(): hub_model(name, list(tags), type="t5", task="feature-extraction", F32=10)
    listed = [t5("a/reads", "T5EncoderModel"), t5("a/marked", "T5ForConditionalGeneration", ["sentence-transformers"]), t5("b/both", "T5ForConditionalGeneration"), hub_model("b/writes", type="t5", task="text-generation", F32=10)]
    for m, cls in zip(listed, ["T5EncoderModel"] + 3 * ["T5ForConditionalGeneration"]):
        m.config["architectures"] = [cls]
    monkeypatch.setattr(huggingface_hub.HfApi, "list_models", lambda self, **how: iter(listed))
    got = json.loads(call(site[1] + "/search", {"text": "x"}, **{"X-Layersmith": site[0].token})[1])
    assert [m["name"] for m in got["found"]] == ["a/reads", "a/marked"]
    assert len(got["other"]) == 2 and all("a part that writes" in m["why"] for m in got["other"])


def test_search_without_internet(site, monkeypatch):
    import huggingface_hub

    def fail(self, **how):
        raise ConnectionError("no network")
    monkeypatch.setattr(huggingface_hub.HfApi, "list_models", fail)
    status, answer = call(site[1] + "/search", {"text": "qwen"}, **{"X-Layersmith": site[0].token})
    assert status == 502 and "type a full name" in answer


# ---- progress while a model is added
def test_steps_are_told_in_order(tmp_path):
    from layersmith.view.compare import _load
    llama().save_pretrained(tmp_path / "small")
    told = []
    _load(str(tmp_path / "small"), lambda *a: told.append(a))
    steps = [t[0] for t in told]
    assert steps == sorted(steps, key=["open", "read"].index) and set(steps) == {"open", "read"}
    shares = [t[1] / t[2] for t in told if t[0] == "read"]
    assert shares == sorted(shares) and shares[0] == 0 and shares[-1] == pytest.approx(1)


def test_download_counts_bytes(monkeypatch, tmp_path):
    import huggingface_hub
    from types import SimpleNamespace as N
    from layersmith.view import loading
    file = lambda name, size, new=True: N(filename=name, file_size=size, will_download=new)
    asked, told, index = [], [], tmp_path / "index.json"
    one, two = "model.safetensors-00001-of-00002.safetensors", "model.safetensors-00002-of-00002.safetensors"          # named as in Qwen3.5
    index.write_text(json.dumps({"weight_map": {"a": one, "b": one, "c": two}}))

    def download(name, dry_run=False, allow_patterns=None, tqdm_class=None):
        assert dry_run
        return [file("model.safetensors.index.json", 1), file(one, 100), file(two, 50, False), file("pytorch_model.bin", 900), file("consolidated.safetensors", 150)]
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda name, f: str(index))
    monkeypatch.setattr(loading, "_need", lambda name: None)
    monkeypatch.setattr(loading, "_pull", lambda *a: asked.append(a[:4]))
    loading._fetch("some/model", lambda *a: told.append(a))
    assert asked == [("some/model", [one], 100, True)]


@pytest.mark.skipif(tf.__version__.startswith("4."), reason="transformers 4 needs a restart")
def test_library_installed_later_is_found_without_a_restart(monkeypatch, tmp_path):
    import sys
    import types
    from functools import lru_cache
    from transformers.utils import import_utils
    from layersmith.view.loading import _look_again
    here = lru_cache(lambda: (tmp_path / "made_up_lib.py").exists())
    monkeypatch.setattr(import_utils, "is_made_up_available", here, raising=False)
    monkeypatch.syspath_prepend(tmp_path)
    file = tmp_path / "modeling_made_up.py"
    file.write_text("if is_made_up_available():\n    import made_up_lib\n")
    loaded = types.ModuleType("transformers.models.made_up")
    loaded.__file__, loaded.is_made_up_available = str(file), here
    monkeypatch.setitem(sys.modules, loaded.__name__, loaded)

    def make():
        if not here():
            raise ImportError("\nNeeds made_up. Please note that you may need to restart your runtime after installation.\n")
        return loaded.made_up_lib.answer
    with pytest.raises(ImportError, match="^Needs made_up. Then add the model again.$"):
        _look_again(make)
    (tmp_path / "made_up_lib.py").write_text("answer = 42")
    assert _look_again(make) == 42


def test_picture_models_are_opened_by_name(tmp_path):
    text = dict(BASE, model_type="mistral", num_key_value_heads=2, head_dim=16)
    seen = dict(model_type="pixtral", hidden_size=64, intermediate_size=96, num_hidden_layers=1, num_attention_heads=4, head_dim=16)
    m = tf.AutoModelForImageTextToText.from_config(tf.Mistral3Config(text_config=text, vision_config=seen))
    m.save_pretrained(tmp_path / "vl")
    d = inspect_model(str(tmp_path / "vl"))
    assert len(d["blocks"]) == 3 and outline(d) == ["n1", "attn", "add1", "n3", "mlp", "add2"]


@pytest.mark.parametrize("kind, cls, marked", [("Bert", "BertModel", True), ("Bert", "BertModel", False), ("MPNet", "MPNetForMaskedLM", False),
                                               ("XLMRoberta", "XLMRobertaModel", False), ("DistilBert", "DistilBertModel", False), ("Qwen3", "Qwen3Model", True), ("Qwen3", "Qwen3Model", False),
                                               ("Bert", "BertForSequenceClassification", False), ("XLMRoberta", "XLMRobertaForSequenceClassification", False)])
def test_embedding_models_are_opened_without_logits(tmp_path, kind, cls, marked):
    config = getattr(tf, kind + "Config")(**({**BASE, "dim": 64, "hidden_dim": 128, "n_layers": 3, "n_heads": 4} if kind == "DistilBert" else
                                             {**BASE, "num_key_value_heads": 2, "head_dim": 16} if kind == "Qwen3" else BASE))
    getattr(tf, cls)(config).save_pretrained(tmp_path / "m")
    if marked:
        (tmp_path / "m" / "modules.json").write_text("[]")
    d = inspect_model(str(tmp_path / "m"))
    assert len(d["blocks"]) == 3 and d["check"]["ok"], d["check"]["wrong"]
    assert "Logits" not in json.dumps(d)


@pytest.mark.parametrize("cls", ["BloomForCausalLM", "BloomModel"])
def test_a_model_that_writes_keeps_its_logits(tmp_path, cls):
    getattr(tf, cls)(tf.BloomConfig(vocab_size=500, hidden_size=64, n_layer=2, n_head=4)).save_pretrained(tmp_path / "m")
    assert "Logits" in json.dumps(inspect_model(str(tmp_path / "m")))


@pytest.mark.parametrize("cls", ["BertModel", "BertForMaskedLM"])
def test_files_that_do_not_fit_are_not_drawn(tmp_path, cls):
    from safetensors.torch import load_file, save_file
    getattr(tf, cls)(tf.BertConfig(**BASE)).save_pretrained(tmp_path / "m")
    file = tmp_path / "m" / "model.safetensors"
    save_file({k.replace("intermediate.dense", "mlp.gated"): v for k, v in load_file(file).items()}, file, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="weights of its blocks are missing"):
        inspect_model(str(tmp_path / "m"))


@pytest.mark.parametrize("known", [True, False])
def test_the_own_code_of_a_model_is_never_run(tmp_path, monkeypatch, known):
    from layersmith.view import loading
    asked, ran = [], tmp_path / "ran"
    monkeypatch.setattr("builtins.input", lambda *a: asked.append(a) or "y")       # someone who says yes in the terminal
    llama().save_pretrained(tmp_path / "m")
    file = tmp_path / "m" / "config.json"
    config = json.loads(file.read_text()) | {"auto_map": {"AutoConfig": "own.C", "AutoModelForCausalLM": "own.M"}}
    file.write_text(json.dumps(config if known else config | {"model_type": "nobody_knows"}))
    (tmp_path / "m" / "own.py").write_text(f"open({str(ran)!r}, 'w')")
    if known:           # transformers has its own version of it
        assert inspect_model(str(tmp_path / "m"))["check"]["ok"]
    else:
        with pytest.raises(ValueError, match="needs code of its own"):
            inspect_model(str(tmp_path / "m"))
        with pytest.raises(ValueError, match="needs code of its own"):      # known before the weights are downloaded
            loading._need(str(tmp_path / "m"))
    assert not asked and not ran.exists()


@pytest.mark.parametrize("kind", ["Bert", "Roberta", "MPNet", "Electra"])
def test_the_mlp_of_bert_is_put_together(kind):
    m = getattr(tf, kind + "Model")(getattr(tf, kind + "Config")(**BASE))
    d = inspect_model(m, "x")
    assert d["check"]["ok"], d["check"]["wrong"]
    assert outline(d) == ["attn", "mlp", "add2", "n5"]
    assert fact(d, "Sizes", "MLP inner size")[0] == "128" and fact(d, "How it is built", "Norms per block")[0] == "2"
    assert d["blocks"][0]["mlp"] == 2 * 64 * 128 + 64 + 128
    assert fact(d, "Memory", "KV cache for 1,000 tokens, 16-bit")[0] == "none, it reads all tokens at once"
    assert all(k == 0 for k, _ in d["memory"]["kv"])        # the Memory view of the page adds these up


T5 = dict(vocab_size=500, d_model=64, d_kv=16, d_ff=128, num_layers=3, num_heads=4)


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
@pytest.mark.parametrize("kind, act", [("T5", "relu"), ("T5", "gated-gelu"), ("MT5", "gated-gelu"), ("UMT5", "gated-gelu")])
def test_the_reading_part_of_t5(kind, act, attention):
    config = getattr(tf, kind + "Config")(**T5, feed_forward_proj=act)
    try:
        m = getattr(tf, kind + "EncoderModel")._from_config(config, attn_implementation=attention)
    except ValueError:
        pytest.skip("this transformers has only one kind of attention for it")
    d = inspect_model(m, "x")
    assert d["check"]["ok"], d["check"]["wrong"]
    assert d["n"] == 3 and outline(d) == ["n1", "attn", "add1", "n3", "mlp", "add2"]
    assert sum(d["share"]) == d["size"]["n"] == sum(p.numel() for p in m.parameters())
    assert [r["k"] for r in d["pre"]] == ["embed"] and "worked out again from the Q, K and V" in " ".join(d["check"]["said"])
    tables = [sum("Distance table" in json.dumps(r) for r in g["rows"]) for g in d["groups"]]
    assert tables == ([1] if kind == "UMT5" else [1, 0])        # only the first block of T5 has one, and the others use it too
    assert "softmax(QKᵀ + distance table) × V" in json.dumps(d["groups"][-1], ensure_ascii=False)
    assert fact(d, "How it is built", "Position")[0] == "distance table" and fact(d, "How it is built", "Norm")[0] == "RMSNorm"
    assert fact(d, "How it is built", "MLP")[0] == ("ReLU" if act == "relu" else "GeGLU, gated")


@pytest.mark.parametrize("marked", [True, False])
def test_t5_is_opened_by_name(tmp_path, marked):
    (tf.T5ForConditionalGeneration if marked else tf.T5EncoderModel)(tf.T5Config(**T5)).save_pretrained(tmp_path / "m")
    if marked:          # sentence-transformers uses only the part that reads
        (tmp_path / "m" / "modules.json").write_text("[]")
    d = inspect_model(str(tmp_path / "m"))
    assert d["cls"] == "T5EncoderModel" and d["n"] == 3 and d["check"]["ok"] and "Logits" not in json.dumps(d)


def test_t5_that_also_writes_is_refused_with_the_reason(tmp_path):
    from layersmith.view import loading
    tf.T5ForConditionalGeneration(tf.T5Config(**T5)).save_pretrained(tmp_path / "m")
    for load in (inspect_model, loading._need):         # also before the weights are downloaded
        with pytest.raises(ValueError, match="a part that writes.*AutoModelForTextEncoding"):
            load(str(tmp_path / "m"))


def test_the_divisor_is_shown_when_q_was_divided_earlier():
    m = tf.OPTForCausalLM(tf.OPTConfig(vocab_size=500, hidden_size=64, ffn_dim=128, num_hidden_layers=2, num_attention_heads=4, word_embed_proj_dim=64))
    assert "softmax(QKᵀ ÷ √16, masked)" in json.dumps(inspect_model(m, "x"), ensure_ascii=False)


def test_a_learned_distance_table_is_not_alibi():
    d = inspect_model(tf.MPNetModel(tf.MPNetConfig(**BASE)), "x")
    assert "QKᵀ ÷ √16 + distance table" in json.dumps(d, ensure_ascii=False) and "worked out again from the Q, K and V" in " ".join(d["check"]["said"])
    assert fact(d, "How it is built", "Position")[0] == "distance table"
    assert [r["d"]["title"] for r in d["pre"] + d["post"] if r["k"] == "distance"] == ["Distance table"]


def test_the_mark_of_sentence_transformers_counts(tmp_path):
    tf.Qwen3ForCausalLM(tf.Qwen3Config(**BASE, num_key_value_heads=2, head_dim=16)).save_pretrained(tmp_path / "m")
    assert "Logits" in json.dumps(inspect_model(str(tmp_path / "m")))
    (tmp_path / "m" / "modules.json").write_text("[]")
    assert "Logits" not in json.dumps(inspect_model(str(tmp_path / "m")))


def test_a_model_without_a_cache_option(monkeypatch):
    m = tf.BertModel(tf.BertConfig(**BASE)).eval()
    real = m.forward
    m.forward = lambda input_ids: real(input_ids=input_ids)
    assert inspect_model(m, "x")["check"]["ok"]


def test_blocks_that_are_not_called_as_a_whole():
    d = inspect_model(tf.SqueezeBertModel(tf.SqueezeBertConfig(**BASE, embedding_size=64)), "x")
    assert len(d["blocks"]) == 3 and not d["check"]["ok"]


@pytest.mark.parametrize("kind", ["bert", "llama"])
def test_lora_does_not_change_the_size_of_the_mlp(kind):
    class Lora(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base, self.a, self.b = base, torch.nn.Linear(base.in_features, 4, bias=False), torch.nn.Linear(4, base.out_features, bias=False)

        def forward(self, x):
            return self.base(x) + self.b(self.a(x))
    m = tf.BertModel(tf.BertConfig(**BASE)) if kind == "bert" else llama()
    for block in m.encoder.layer if kind == "bert" else m.model.layers:
        for part, name in ([(block.intermediate, "dense"), (block.output, "dense")] if kind == "bert" else [(block.mlp, x) for x in ("gate_proj", "up_proj", "down_proj")]):
            setattr(part, name, Lora(getattr(part, name)))
    d = inspect_model(m, "x")
    assert d["check"]["ok"] and fact(d, "Sizes", "MLP inner size")[0] == "128"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@pytest.mark.parametrize("make", [lambda: tf.BertModel(tf.BertConfig(**BASE)), llama, lambda: build(tf.GPT2Config(vocab_size=500, n_embd=64, n_layer=2, n_head=4))])
def test_the_check_works_on_an_apple_gpu(make):
    m = make()
    cpu, gpu = inspect_model(m, "x"), inspect_model(m.to("mps"), "x")
    assert gpu["check"]["ok"], gpu["check"]["wrong"]
    assert gpu["check"]["said"] == cpu["check"]["said"] and gpu["facts"]["How it is built"] == cpu["facts"]["How it is built"]


def test_the_segment_table_is_not_called_a_position_table():
    d = inspect_model(tf.BertModel(tf.BertConfig(**BASE)), "x")
    titles = [x["d"]["title"] for x in d["pre"] if x["k"] in ("segment", "pos")]
    assert sorted(titles) == ["Learned position table", "Segment table"]


def test_the_part_that_joins_pictures_and_text_is_not_the_model():
    text = dict(BASE, model_type="mistral", num_key_value_heads=2, head_dim=16, pad_token_id=0)
    seen = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=5, num_attention_heads=4)
    m = tf.AutoModelForImageTextToText.from_config(tf.Idefics2Config(text_config=text, vision_config=seen, image_token_id=5))
    assert len(inspect_model(m)["blocks"]) == 3


def test_one_model_at_a_time_and_progress(site):
    import threading
    server, url = site
    key, go, here = {"X-Layersmith": server.token}, threading.Event(), threading.Event()
    item = server.data[0]

    def slow(name, tell):
        tell("download", 0, 1000)
        time.sleep(0.2)
        tell("download", 250, 1000)
        here.set()
        go.wait(20)
        return item
    server.load = slow
    assert call(url + "/add", {"name": "a/b"}, **key)[0] == 202
    assert here.wait(20)
    server.job.began -= 100
    server.job.recent[0] = (server.job.recent[0][0] - 5, 0)
    now = json.loads(call(url + "/progress", {}, **key)[1])
    assert (now["state"], now["step"], now["done"], now["total"]) == ("working", "download", 250, 1000)
    assert now["seconds"] >= 100 and 30 < now["speed"] < 60 and now["left"] == pytest.approx(750 / now["speed"], abs=1.5)
    status, answer = call(url + "/add", {"name": "c/d"}, **key)
    assert status == 409 and "a/b is still loading" in answer
    go.set()
    for _ in range(200):
        now = json.loads(call(url + "/progress", {}, **key)[1])
        if now["state"] == "done":
            break
        time.sleep(0.02)
    assert now["item"]["name"] == "first" and now["models"] == 2 and "left" not in now


def test_older_hub_tells_the_size_only(monkeypatch):
    import huggingface_hub
    from types import SimpleNamespace as N
    from layersmith.view import loading
    asked, told = [], []
    files = [N(rfilename="model.safetensors", size=100), N(rfilename="pytorch_model.bin", size=100), N(rfilename="config.json", size=1)]
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda name, allow_patterns=None: None)
    monkeypatch.setattr(loading, "_pull", lambda *a: asked.append(a[:4]))
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", lambda self, name, files_metadata: N(siblings=files))
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda name, file: None)
    monkeypatch.setattr(loading, "_need", lambda name: None)
    loading._fetch("some/model", lambda *a: told.append(a))
    assert asked == [("some/model", ["model.safetensors"], 100, False)]
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda name, file: "/here/" + file)
    loading._fetch("some/model", lambda *a: told.append(a))
    assert len(asked) == 1


def test_missing_library_is_told_before_the_download(monkeypatch):
    import huggingface_hub
    from types import SimpleNamespace as N
    from layersmith.view.loading import _fetch

    def download(name, dry_run=False, **more):
        assert dry_run, "downloaded too early"
        return [N(filename="model.safetensors", file_size=100, will_download=True)]

    def missing(config, **more):
        raise ImportError("\nThis model requires the timm library.")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(tf.AutoConfig, "from_pretrained", lambda name, **more: None)
    monkeypatch.setattr(tf.AutoModelForCausalLM, "from_config", missing)
    with pytest.raises(ImportError, match="timm library.*Nothing was downloaded yet"):
        _fetch("some/model", lambda *a: None)


# ---- removing a model
def fake_cache(folder, repo, size=5000):
    """A folder laid out as Hugging Face does, so no test comes near the real one."""
    top = folder / ("models--" + repo.replace("/", "--"))
    for part in ("blobs", "refs", "snapshots/abc123"):
        (top / part).mkdir(parents=True)
    (top / "refs" / "main").write_text("abc123")
    (top / "blobs" / "b1").write_bytes(b"x" * size)
    (top / "snapshots" / "abc123" / "model.safetensors").symlink_to("../../blobs/b1")
    return top


def test_remove_keeps_the_files_unless_asked(site, monkeypatch, tmp_path):
    from huggingface_hub import constants
    server, url = site
    key = {"X-Layersmith": server.token}
    hub = tmp_path / "hub"
    mine, other = fake_cache(hub, "a/mine"), fake_cache(hub, "a/mine-too")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    first = server.data[0]
    server.load = lambda name, tell: {**{k: v for k, v in first.items() if k != "key"}, "name": name, "repo": name}
    ask = lambda path, **q: (lambda r: (r[0], json.loads(r[1])))(call(url + path, q, **key))
    assert call(url + "/remove", {"key": first["key"]})[0] == 403
    assert ask("/remove", key=first["key"])[0] == 409 and len(server.data) == 1          # the only one stays
    one = add(url, "a/mine", key)["item"]
    assert "repo" not in one and "a/mine-too" not in call(url)[1]
    assert ask("/files", key=one["key"]) == (200, {"size": 5000, "repo": "a/mine"})
    assert ask("/files", key=first["key"])[1]["size"] is None
    assert ask("/remove", key=one["key"]) == (200, {"freed": 0}) and mine.exists() and len(server.data) == 1
    assert ask("/remove", key=one["key"], files=True)[1]["gone"] and mine.exists()       # already off the page: nothing is deleted
    two = add(url, "a/mine", key)["item"]
    assert ask("/remove", key=two["key"], files="yes")[1] == {"freed": 0} and mine.exists()
    three = add(url, "a/mine", key)["item"]
    assert ask("/remove", key=three["key"], files=True) == (200, {"freed": 5000})
    assert not mine.exists() and (other / "blobs" / "b1").exists() and [m["name"] for m in server.data] == ["first"]


def test_files_are_not_deleted_while_a_model_loads(site, monkeypatch, tmp_path):
    from huggingface_hub import constants
    from types import SimpleNamespace as N
    server, url = site
    mine = fake_cache(tmp_path / "hub", "a/mine")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    server.data.append({**server.data[0], "key": "k2", "repo": "a/mine"})
    server.job = N(state="working", name="c/d")
    status, answer = call(url + "/remove", {"key": "k2", "files": True}, **{"X-Layersmith": server.token})
    assert status == 409 and "still loading" in answer and mine.exists() and len(server.data) == 2


def test_full_names_stay_out_of_saved_pages():
    from layersmith.view.compare import _render
    assert "secret-org" not in _render([{**inspect_model(llama(), "x"), "repo": "secret-org/x"}], {})


def test_only_the_chosen_model_is_deleted_when_two_share_a_version(monkeypatch, tmp_path):
    # distilgpt2 and distilbert/distilgpt2 are one repository under two names, so both folders have the same commit
    from huggingface_hub import constants
    from layersmith.view.server import _files
    names = ["gpt", "org/gpt", "other/gpt"]
    for chosen in names:
        hub = tmp_path / chosen.replace("/", "-")
        folders = {n: fake_cache(hub, n) for n in names}
        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
        _files(chosen)[1]()
        assert [n for n in names if not folders[n].exists()] == [chosen]
        assert all((folders[n] / "snapshots/abc123/model.safetensors").read_bytes() for n in names if n != chosen)


# ---- cancelling
@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    """The downloading process gets this stand-in for huggingface_hub, so nothing is really downloaded."""
    from huggingface_hub import constants
    package = tmp_path / "lib" / "huggingface_hub"
    package.mkdir(parents=True)
    (package / "utils.py").write_text("class tqdm:\n    def __init__(self, *a, **k): pass\n    def update(self, n=1): pass\n")
    (package / "__init__.py").write_text('''
import os, pathlib, time
def snapshot_download(name, allow_patterns, cache_dir, tqdm_class=None):
    print("noise on stdout")
    if name == "a/broken":
        raise OSError("disk is full")
    if name == "a/dies":
        os._exit(3)
    blobs = pathlib.Path(cache_dir) / ("models--" + name.replace("/", "--")) / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    (blobs / "pid").write_text(str(os.getpid()))
    (blobs / "new.incomplete").write_text("half")
    net, disk = (tqdm_class(total=0, unit="B") for _ in "ab")
    net.update(60); disk.update(10); time.sleep(0.15); net.update(10)
    if name == "a/slow":
        time.sleep(60)
''')
    monkeypatch.syspath_prepend(str(tmp_path / "lib"))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    return tmp_path / "hub"


def test_download_in_its_own_process(fake_hub):
    from layersmith.view.loading import _pull
    told = []
    _pull("a/fast", ["x"], 100, True, lambda *a: told.append(a))
    assert told[0] == ("download", 0, 100) and told[-1] == ("download", 100, 100)
    assert 60 in [t[1] for t in told] and [t[1] for t in told] == sorted(t[1] for t in told)
    with pytest.raises(OSError, match="disk is full"):
        _pull("a/broken", ["x"], 100, True, lambda *a: None)
    with pytest.raises(OSError, match="before it was complete"):
        _pull("a/dies", ["x"], 100, True, lambda *a: None)


def test_cancel_ends_the_download_and_deletes_only_its_unfinished_file(fake_hub):
    import os
    import time
    from layersmith.view.loading import Stopped, _pull
    blobs = fake_hub / "models--a--slow" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "done").write_text("complete")
    (blobs / "older.incomplete").write_text("not ours")

    def tell(step, done, total):
        if done:
            raise Stopped
    began = time.monotonic()
    with pytest.raises(Stopped) as e:
        _pull("a/slow", ["x"], 100, True, tell)
    assert time.monotonic() - began < 20 and "deleted" in e.value.note
    assert sorted(p.name for p in blobs.iterdir()) == ["done", "older.incomplete", "pid"]
    if os.name == "posix":
        with pytest.raises(ProcessLookupError):
            os.kill(int((blobs / "pid").read_text()), 0)


def test_files_another_program_still_writes_are_kept(tmp_path):
    import threading
    import time
    from layersmith.view.loading import _clear
    ours, theirs, end = tmp_path / "a.incomplete", tmp_path / "b.incomplete", threading.Event()
    ours.write_text("x"), theirs.write_text("x")

    def write():
        while not end.is_set():
            with theirs.open("a") as f:
                f.write("x")
            time.sleep(0.02)
    t = threading.Thread(target=write)
    t.start()
    try:
        _clear([ours, theirs])
    finally:
        end.set()
        t.join()
    assert not ours.exists() and theirs.exists()


def test_cancel_over_http(site):
    import time
    server, url = site
    key = {"X-Layersmith": server.token}

    def load(name, tell):
        while True:
            tell("download", 1, 100)
            time.sleep(0.01)
    server.load = load
    assert call(url + "/add", {"name": "a/b"}, **key)[0] == 202
    assert call(url + "/cancel", {})[0] == 403 and server.job.state == "working"
    assert call(url + "/cancel", {}, **key)[0] == 200
    for _ in range(300):
        now = json.loads(call(url + "/progress", {}, **key)[1])
        if now["state"] != "working":
            break
        time.sleep(0.01)
    assert now["state"] == "cancelled" and len(server.data) == 1
    assert call(url + "/cancel", {}, **key)[0] == 200             # nothing to cancel is fine
    server.load = lambda name, tell: {**{k: v for k, v in server.data[0].items() if k != "key"}, "name": name}
    assert add(url, "a/again", key)["state"] == "done" and len(server.data) == 2


# ---- how the heads share keys and values
@pytest.mark.parametrize("heads, kv, text", [(4, 4, ""), (4, 2, "2 groups × 2 Q heads"), (4, 1, "1 group × 4 Q heads")])
def test_heads_are_drawn_in_their_groups(heads, kv, text):
    cfg = tf.LlamaConfig(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=heads, num_key_value_heads=kv)
    d = inspect_model(tf.AutoModelForCausalLM.from_config(cfg), "x")
    rows = [r["d"] for part in d["groups"][0]["rows"] if part["k"] == "attn" for r in part["rows"]]
    found = [r["split"] for r in rows if r.get("split")]
    assert [(s["groups"], s["each"], s["drawn"], s["text"], s["more"]) for s in found] == [(kv, heads // kv, kv, text, "")]
    assert fact(d, "Sizes", "Q heads per K, V head")[1] == heads / kv


def test_very_many_heads_are_drawn_in_part():
    from layersmith.view.inspect import _groups
    s = _groups(128, 128)
    assert s["drawn"] == 48 and s["more"] == "and 80 more like these"
    assert _groups(96, 8)["drawn"] == 8 and _groups(71, 1)["drawn"] == 1 and _groups(64, 8)["drawn"] == 8


# ---- attention that changes from block to block
def gemma_with_shared_kv(kind):
    small = dict(vocab_size=300, vocab_size_per_layer_input=300, hidden_size=64, hidden_size_per_layer_input=8, num_hidden_layers=6,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=2, num_kv_shared_layers=2,
                 max_position_embeddings=256, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                 layer_types=["sliding_attention", "full_attention"] * 3)
    if kind == "Gemma3n":
        return build(tf.Gemma3nTextConfig(**small, intermediate_size=[96] * 6, laurel_rank=4, activation_sparsity_pattern=[0.9] * 2 + [0.0] * 4))
    if not hasattr(tf, "Gemma4TextConfig"):
        pytest.skip("this transformers has no Gemma 4")
    return build(tf.Gemma4TextConfig(**small, intermediate_size=96, global_head_dim=32))


@pytest.mark.parametrize("kind", ["Gemma3n", "Gemma4"])
def test_blocks_that_reuse_k_and_v(kind):
    model = gemma_with_shared_kv(kind)
    d = inspect_model(model, "x")
    seen = {}
    for g in d["groups"]:
        rows = {r["k"]: r["d"] for part in g["rows"] if part["k"] == "attn" for r in part["rows"]}
        order = [r["k"] for part in g["rows"] if part["k"] == "attn" for r in part["rows"]]
        assert "core" in rows and "split" in rows["heads"] and "repeat" not in order[:order.index("reuse") if "reuse" in rows else 0]
        for i in g["idx"]:
            seen[i] = rows.get("reuse", {}).get("title"), rows["label"]["sub"]
    assert [seen[i][0] for i in range(6)] == [None] * 4 + ["K, V reused from block 2", "K, V reused from block 3"]
    assert [seen[i][1] for i in range(6)] == ["sees the last 2 tokens", "sees all earlier tokens"] * 3
    assert [bool(k) for k, _ in d["memory"]["kv"]] == [True] * 4 + [False] * 2
    built = {k: v for k, v, _ in d["facts"]["How it is built"]}
    assert built["Position"] == "RoPE" and built["K, V reused"] == "in 2 of 6 blocks" and built["MLP"].startswith("GeGLU")
    assert built["Attention reach"] == "3 blocks see last 2, 3 blocks see all" and "or" not in built["MLP"]
    assert fact(d, "Sizes", "MLP inner size")[1] == 96
    assert built["Drawing"] == "checked" and d["check"]["ok"], d["check"]["wrong"]
    names = [r["d"]["title"] for r in d["groups"][0]["rows"] if r["k"].startswith("part:")]
    assert names == (["altup: predict", "laurel", "altup: correct", "altup: scale_corrected_output"] if kind == "Gemma3n" else []) + ["Per-layer input"]
    assert "pos" not in [r["k"] for r in d["pre"]]                  # the second embedding is not a position table


def test_the_reach_is_what_the_model_really_looks_at():
    model = gemma_with_shared_kv("Gemma3n")
    model.set_attn_implementation("eager")
    with torch.no_grad():
        looks = model(input_ids=torch.arange(3, 10)[None], output_attentions=True, use_cache=False).attentions
    d = inspect_model(model, "x")
    near = {i: "last" in part["rows"][0]["d"]["sub"] for g in d["groups"] for part in g["rows"] if part["k"] == "attn" for i in g["idx"]}
    assert [bool((a[0, :, -1, 0] == 0).all()) for a in looks] == [near[i] for i in range(6)]


def test_no_reach_is_shown_without_a_window():
    d = inspect_model(llama(), "x")
    assert all("sees" not in (r["d"].get("sub") or "") for part in d["groups"][0]["rows"] if part["k"] == "attn" for r in part["rows"])


@pytest.mark.skipif(not hasattr(tf, "Qwen4TextConfig"), reason="this transformers has no Qwen 4")
def test_helper_parts_are_not_taken_for_attention():
    small = dict(BASE, num_hidden_layers=4, num_key_value_heads=2, head_dim=16)
    d = inspect_model(build(tf.Qwen4TextConfig(**small)), "x")
    for g in d["groups"]:
        kinds = [r["k"] for r in g["rows"]]
        assert kinds.count("attn") == kinds.count("mlp") == 1 and "part:attn_hyper_connection" in kinds


# ---- a design nobody has seen before: every step has to show up, or the page has to say that it does not
def odd(change):
    model = llama().eval()
    for layer in model.model.layers:
        change(layer)
    return inspect_model(model, "odd")


def rewire(layer, forward):
    layer.forward = forward.__get__(layer)


def test_an_unknown_part_is_drawn_where_it_runs():
    def change(layer):
        layer.zorp = torch.nn.Sequential(torch.nn.Linear(64, 5), torch.nn.Tanh(), torch.nn.Linear(5, 64))

        def forward(self, hidden_states, **more):
            a = self.input_layernorm(hidden_states)
            side = self.zorp(a)
            x = hidden_states + self.self_attn(a, **more)[0] + side
            return x + self.mlp(self.post_attention_layernorm(x))
        rewire(layer, forward)
    d = odd(change)
    keys = [r["k"] for r in d["groups"][0]["rows"]]
    assert keys == ["n1", "part:zorp", "attn", "add1", "n3", "mlp", "add2"] and d["check"]["ok"]
    box = d["groups"][0]["rows"][1]["d"]
    assert box["sub"] == "64 → 5, tanh, 5 → 64" and "self_attn" in box["note"]


def test_attention_is_found_whatever_it_is_called():
    def change(layer):
        layer.flubber, layer.wibble = layer.self_attn, layer.mlp
        del layer.self_attn, layer.mlp

        def forward(self, hidden_states, **more):
            x = hidden_states + self.flubber(self.input_layernorm(hidden_states), **more)[0]
            return x + self.wibble(self.post_attention_layernorm(x))
        rewire(layer, forward)
    d = odd(change)
    assert [r["k"] for r in d["groups"][0]["rows"]] == ["n1", "attn", "add1", "n3", "mlp", "add2"]
    assert fact(d, "Sizes", "K, V heads")[1] == 2 and d["check"]["ok"]


def test_plain_arithmetic_in_a_block_is_drawn():
    def change(layer):
        def forward(self, hidden_states, **more):
            x = hidden_states + self.self_attn(self.input_layernorm(hidden_states), **more)[0]
            y = self.mlp(self.post_attention_layernorm(x))
            return torch.cummax(x, 1).values + y * 0.5
        rewire(layer, forward)
    rows = odd(change)["groups"][0]["rows"]
    assert any(r["k"] == "part:Arithmetic" and "cummax" in r["d"]["sub"] for r in rows)
    assert [r["d"]["sub"] for r in rows if r["k"].startswith("add")] == ["add to token", "add to token, scaled"]


def test_the_check_says_what_it_cannot_vouch_for():
    def unused(layer):
        layer.lost = torch.nn.Parameter(torch.ones(4))
    d = odd(unused)
    assert not d["check"]["ok"] and "lost did nothing" in " ".join(d["check"]["wrong"])
    assert fact(d, "How it is built", "Drawing")[0] == "partly read"

    d = odd(lambda layer: own_attention(layer, after=lambda share: share ** 2))
    assert not d["check"]["ok"] and "gives another result" in " ".join(d["check"]["wrong"])


def own_attention(layer, scores=lambda s: s, after=lambda s: s):
    """Attention written by hand, with something odd done to its scores before or after the softmax."""
    att = layer.self_attn
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        delattr(att, name)
    att.a, att.b, att.c, att.o = (torch.nn.Linear(*n, bias=False) for n in ((64, 32), (64, 32), (64, 32), (32, 64)))

    def forward(self, hidden_states, **more):
        q, k, v = (p(hidden_states).view(1, -1, 2, 16).transpose(1, 2) for p in (self.a, self.b, self.c))
        s = after(scores((q @ k.transpose(-1, -2)) / 4).softmax(-1))
        return self.o((s @ v).transpose(1, 2).reshape(1, -1, 32)), None
    att.forward = forward.__get__(att)


def test_an_extra_step_in_the_scores_is_drawn():
    d = odd(lambda layer: own_attention(layer, scores=lambda s: s + s.roll(1, -1)))
    rows = next(r["rows"] for r in d["groups"][0]["rows"] if r["k"] == "attn")
    assert "extra" in [r["k"] for r in rows] and "+ extra" in next(r["d"]["sub"] for r in rows if r["k"] == "core")
    # what is worked out again and what is only read are told apart
    text = " ".join(d["check"]["said"])
    assert "was read from the steps" in text and "worked out again from" not in text


def test_the_divisor_is_measured():
    cfg = tf.GraniteConfig(**{**BASE, "num_key_value_heads": 2, "attention_multiplier": 0.05})
    model = build(cfg)
    model.set_attn_implementation("eager")
    d = inspect_model(model, "x")
    assert "√400" in next(r["d"]["sub"] for p in d["groups"][0]["rows"] if p["k"] == "attn" for r in p["rows"] if r["k"] == "core") and d["check"]["ok"]


def test_blocks_with_the_same_steps_stay_together():
    cfg = dict(BASE, num_hidden_layers=10, num_key_value_heads=2, head_dim=16, sliding_window=2, num_kv_shared_layers=4, laurel_rank=4,
               hidden_size_per_layer_input=8, vocab_size_per_layer_input=500, activation_sparsity_pattern=[0.0] * 10,
               layer_types=["sliding_attention", "full_attention"] * 5)
    d = inspect_model(build(tf.Gemma3nTextConfig(**{**cfg, "intermediate_size": [128] * 10})), "x")
    assert [g["idx"] for g in d["groups"]] == [[0, 2, 4], [1, 3, 5], [6, 8], [7, 9]]
    assert not any((r["d"].get("title") or "x").isdigit() for r in d["pre"] + d["post"])


# ---- how far back a block sees is measured on the model itself
def reach_of(d):
    return [next(r["rows"][0]["d"].get("sub", "") for r in g["rows"] if r["k"] == "attn") for g in d["groups"]]


@pytest.mark.parametrize("window", [6, 4096])           # shorter than the test text, and far longer
def test_a_window_the_model_obeys_is_measured(window):
    cfg = tf.MistralConfig(**{**BASE, "num_key_value_heads": 2, "sliding_window": window, "max_position_embeddings": 8192})
    model = build(cfg)
    d = inspect_model(model, "x")
    assert reach_of(d) == [f"sees the last {window:,} tokens"]
    assert "was measured" in " ".join(d["check"]["said"])
    assert model.config.sliding_window == window and model.model.layers[0].self_attn.config is model.config        # put back


def test_a_window_the_model_ignores_is_not_drawn():
    """Moshi has a window in its settings but looks at every token."""
    model = llama()
    model.config.sliding_window = 6
    d = inspect_model(model, "x")
    assert reach_of(d) == [""] and not any("settings" in x for x in d["check"]["said"])


@pytest.mark.skipif(not hasattr(tf, "DogeConfig"), reason="this transformers has no Doge")
def test_a_block_that_picks_its_tokens_is_not_said_to_see_the_last_ones():
    d = inspect_model(build(tf.DogeConfig(**{**BASE, "num_key_value_heads": 2, "keep_window_size": 100})), "x")
    assert reach_of(d) == [""] and "picks which earlier tokens it looks at, 100 at most" in " ".join(d["check"]["said"])


def test_weights_that_change_other_weights_count_as_used():
    def change(layer):
        layer.rate = torch.nn.Parameter(torch.full((64,), 0.5))

        def forward(self, hidden_states, **more):
            x = hidden_states + (self.rate * 2).abs() * self.self_attn(self.input_layernorm(hidden_states), **more)[0]
            return x + self.mlp(self.post_attention_layernorm(x))
        rewire(layer, forward)
    assert odd(change)["check"]["ok"]


@pytest.mark.skipif(not hasattr(tf, "GptOssConfig"), reason="this transformers has no GPT-OSS")
@pytest.mark.parametrize("how", ["eager", "sdpa"])
def test_a_window_is_measured_for_each_kind_of_block(how):
    cfg = tf.GptOssConfig(**{**BASE, "num_hidden_layers": 4, "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 50, "num_local_experts": 4,
                             "layer_types": ["sliding_attention", "full_attention"] * 2})
    model = build(cfg)
    try:
        model.set_attn_implementation(how)
    except ValueError:
        pytest.skip("not made for this model")
    d = inspect_model(model, "x")
    assert reach_of(d) == ["sees the last 50 tokens", "sees all earlier tokens"] and d["check"]["ok"]


# ---- parameters and memory
def box_of(d, title):
    rows = [x for r in d["groups"][0]["rows"] for x in r.get("rows", [r])]
    return next(b for r in rows for b in (r["d"].get("pair") or [r["d"]]) if b and b.get("title") == title)


def test_parameters_and_memory_in_the_type_it_was_loaded_in():
    for kind, size in ((torch.float32, 4), (torch.bfloat16, 2)):
        d = inspect_model(llama().to(kind), "x")
        box = box_of(d, "q_proj, k_proj, v_proj")
        assert box["n"] == sum(i["n"] for i in box["info"]) and box["b"] == box["n"] * size
        assert d["size"]["b"] == d["size"]["n"] * size and d["loaded"] == str(kind)[6:]
        assert fact(d, "Memory", "Weights, as loaded")[0].endswith("in " + d["loaded"])


def test_four_bit_weights_count_the_numbers_not_the_bytes():
    from layersmith.view.inspect import _tally

    class Params4bit(torch.nn.Parameter):               # how bitsandbytes keeps them: two numbers in a byte
        pass
    packed = Params4bit(torch.zeros(50, dtype=torch.uint8), requires_grad=False)
    assert _tally([packed]) == {"n": 100, "b": 50}


def test_shared_weights_are_counted_once():
    model = build(tf.LlamaConfig(**{**BASE, "tie_word_embeddings": True}))
    d = inspect_model(model, "x")
    head = next(r["d"] for r in d["post"] if r["k"] == "head")
    assert "n" not in head and d["size"]["n"] == sum(p.numel() for p in model.parameters())


def test_weights_without_a_layer_are_named():
    d = odd(lambda layer: layer.register_parameter("spare", torch.nn.Parameter(torch.ones(4))))
    assert d["groups"][0]["rest"] == {"n": 4, "b": 16, "names": "spare"}


def test_amounts_read_well():
    from layersmith.view.inspect import _amount
    assert _amount({"n": 2048, "b": 4096}) == "2,048 parameters, 4.1\u00a0KB"
    assert _amount({"n": 4194304, "b": 8388608}, 4) == "4.19M parameters, 2.1\u00a0MB"


def test_the_position_table_comes_before_it_is_added():
    d = inspect_model(build(tf.GPT2Config(n_embd=64, n_layer=2, n_head=4, vocab_size=300)), "x")
    assert [r["k"] for r in d["pre"]] == ["embed", "pos", "addpos"]


def test_no_box_repeats_the_blocks():
    d = inspect_model(llama(), "x")
    paths = [i["path"] for r in d["pre"] + d["post"] for i in r["d"].get("info", ())]
    assert not any((d["path"] + ".").startswith(p + ".") for p in paths)


def test_bits_must_be_a_known_size(tmp_path):
    with pytest.raises(ValueError, match="bits"):
        compare(llama(), save=tmp_path / "x.html", bits=5)
    compare(llama(), save=tmp_path / "x.png", bits=4)
    compare(llama(), save=tmp_path / "y.png", params=False)


# ---- the code of a block
def code_of(d, title, group=0):
    c = d["code"]
    return next((c["pieces"][p["key"]], p) for p in c["groups"][group] if c["pieces"][p["key"]]["title"] == title)


def lines_of(piece, part, quiet):
    return [x.strip() for n, x in enumerate(piece["text"].split("\n"), 1) if (n in part["quiet"]) == quiet]


def test_code_is_what_getsource_gives():
    import inspect
    d = inspect_model(llama(), "x")
    cls = type(llama().model.layers[0].self_attn)
    piece, part = code_of(d, "LlamaAttention")
    assert piece["text"] == inspect.getsource(cls).rstrip("\n") and piece["first"] == inspect.getsourcelines(cls)[1]
    assert part["paths"] == ["self_attn"] and piece["where"] == "transformers/models/llama/modeling_llama.py"
    titles = {p["title"] for p in d["code"]["pieces"].values()}
    assert {"LlamaDecoderLayer", "LlamaMLP", "LlamaRMSNorm", "Linear.forward", "apply_rotary_pos_emb"} <= titles


def test_lines_that_did_not_run_are_known():
    d = inspect_model(build(tf.GPT2Config(n_embd=64, n_layer=2, n_head=4, vocab_size=300)), "x")
    piece, part = code_of(d, "GPT2Attention")
    slept, ran = lines_of(piece, part, True), lines_of(piece, part, False)
    assert any("q_attn(" in x for x in slept) and any(x.startswith("def forward") for x in ran) and any("c_proj(" in x for x in ran)
    assert 0 < part["used"] < part["total"]


def test_which_lines_ran():
    from layersmith.view.source import _asleep
    text = """def f(x):
    'words'
    if x:
        a = 1
        # why
        b = 2
    else:
        a = (3 +
             4)
    return a

def g():
    return 0
"""
    assert _asleep(text, {3, 8, 10}) == ([4, 5, 6, 12, 13], 3, 5)


def test_a_replaced_forward_is_the_one_that_is_shown():
    def change(layer):
        def forward(self, x):
            return x * 0.125
        layer.mlp.forward = forward.__get__(layer.mlp)
    piece, part = code_of(odd(change), "LlamaMLP.forward, replaced on this layer")
    assert "x * 0.125" in piece["text"] and part["section"] == "mlp" and not piece["public"]


def plain_forward(self, x):
    return x * 0.125


def test_a_replaced_forward_is_shown_once():
    d = odd(lambda layer: setattr(layer.mlp, "forward", plain_forward.__get__(layer.mlp)))
    assert sum("x * 0.125" in p["text"] for p in d["code"]["pieces"].values()) == 1


def test_own_code_stays_out_of_pages_that_can_be_sent(tmp_path):
    from layersmith.view.compare import _render
    model = llama()

    class Mine(type(model.model.layers[0].mlp)):
        def forward(self, x):
            return super().forward(x) * 0.0625
    for layer in model.model.layers:
        layer.mlp.__class__ = Mine
    compare(model, save=tmp_path / "a.html")
    compare(model, save=tmp_path / "b.html", code=True)
    without, with_it = (tmp_path / "a.html").read_text(encoding="utf-8"), (tmp_path / "b.html").read_text(encoding="utf-8")
    assert "0.0625" not in without and "test_view.py" not in without and "class LlamaAttention" in without
    assert "0.0625" in with_it
    d = inspect_model(model, "x")
    assert "0.0625" in _render([d], {}, "token") and "0.0625" not in _render([d], {}, None)       # localhost, and its download
    assert code_of(d, "Mine")[0]["text"]                                                          # the data itself is not changed


def test_reading_the_code_leaves_a_debugger_alone():
    import sys
    old, mine = sys.gettrace(), lambda *a: None
    try:
        sys.settrace(mine)
        inspect_model(llama(), "x")
        assert sys.gettrace() is mine
    finally:
        sys.settrace(old)


def test_attention_stays_attention_when_its_class_is_used_twice():
    c = tf.BartConfig(vocab_size=300, d_model=64, decoder_layers=2, encoder_layers=2, decoder_attention_heads=4, encoder_attention_heads=4,
                      decoder_ffn_dim=96, encoder_ffn_dim=96, max_position_embeddings=128, is_decoder=True, is_encoder_decoder=False)
    assert code_of(inspect_model(build(c), "x"), "BartAttention")[1]["section"] == "attn"      # its cross-attention does not run here


def whole(d, model):
    """Checked, with every weight counted once."""
    assert d["check"]["ok"], d["check"]["wrong"]
    assert all(g["rest"] is None for g in d["groups"]) and sum(d["share"]) == sum(p.numel() for p in model.parameters())


def box(d, key, part="attn", group=0):
    return next(r["d"] for row in d["groups"][group]["rows"] if row["k"] == part for r in row["rows"] if r["k"] == key)


def test_a_block_that_is_split_over_lists_is_put_together():
    model = build(tf.XLMConfig(vocab_size=300, emb_dim=64, n_layers=2, n_heads=4, is_decoder=True)).train()
    ids = torch.tensor([[1, 2, 3, 4]])

    def state():
        return (list(model.state_dict()), [id(m) for m in model.modules()], [m.training for m in model.modules()], str(model),
                [len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules()], sorted(model.transformer.__dict__))
    before = state()
    d = inspect_model(model, "x")
    assert state() == before                                    # the lists are back where they were
    whole(d, model)
    assert d["split"] and d["n"] == 2 and outline(d) == ["attn", "add1", "n3", "mlp", "add2", "n5"]
    assert box(d, "core")["sub"].startswith("softmax(QKᵀ ÷ √16")
    assert any("separate lists (attentions, layer_norm1, ffns, layer_norm2)" in x for x in d["check"]["said"])
    piece = next(p for p in d["code"]["groups"][0] if p["section"] == "block")
    assert "self.attentions[i](" in d["code"]["pieces"][piece["key"]]["text"] and piece["used"] > 0
    model.eval()
    assert torch.equal(model(ids, use_cache=False).logits, model(ids, use_cache=False).logits)


def test_a_model_is_put_back_when_reading_fails(monkeypatch):
    model = build(tf.XLMConfig(vocab_size=300, emb_dim=64, n_layers=2, n_heads=4, is_decoder=True))
    before = list(model.transformer._modules)

    def broken(*a, **k):
        raise RuntimeError("stop")
    monkeypatch.setattr("layersmith.view.inspect._read_model", broken)
    with pytest.raises(RuntimeError):
        inspect_model(model, "x")
    assert list(model.transformer._modules) == before and "attentions" not in model.transformer.__dict__


def test_attention_with_bare_weights():
    model = build(tf.XLNetConfig(vocab_size=300, d_model=64, n_layer=2, n_head=4, d_inner=96))
    d = inspect_model(model, "x")
    whole(d, model)
    assert [i["path"].rpartition(".")[2] for i in box(d, "qkv")["info"]] == ["q", "k", "v"]
    learned = box(d, "extra")["sub"].partition("learned: ")[2].split("\n")[0].split(", ")
    assert "r" in learned and "o" not in learned                # o comes after the attention, in a box of its own


def test_attention_that_runs_twice_in_a_layer():
    model = build(tf.ProphetNetConfig(vocab_size=300, hidden_size=64, num_decoder_layers=2, num_encoder_layers=2, num_decoder_attention_heads=4,
                                      num_encoder_attention_heads=4, decoder_ffn_dim=96, encoder_ffn_dim=96, is_decoder=True, is_encoder_decoder=False))
    d = inspect_model(model, "x")
    assert d["check"]["ok"], d["check"]["wrong"]
    assert {"core", "core2"} <= set(steps(d, "attn"))


def test_later_tokens_are_noticed():
    config = dict(vocab_size=300, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=96)
    both = inspect_model(build(tf.BertConfig(**config)), "x")
    past = inspect_model(build(tf.BertConfig(**config, is_decoder=True)), "x")
    assert "later ones too" in fact(both, "How it is built", "Attention reach")[0]
    assert "later" not in fact(past, "How it is built", "Attention reach")[0]


def test_a_gate_next_to_the_attention_is_drawn():
    class Gated(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner, self.gate = inner, torch.nn.Linear(64, 64)

        def forward(self, hidden_states, **more):
            out, *rest = self.inner(hidden_states=hidden_states, **more)
            return (out * torch.sigmoid(self.gate(hidden_states)), *rest)
    model = llama()
    for layer in model.model.layers:
        layer.self_attn = Gated(layer.self_attn)
    d = inspect_model(model, "x")
    whole(d, model)
    gate = box(d, "side:gate")
    assert "sigmoid" in gate["sub"] and gate["n"] == 64 * 65 and gate["note"] == "It changes the result of the attention."


def test_a_layer_that_is_not_drawn_is_named(monkeypatch):
    monkeypatch.setattr("layersmith.view.inspect._draw_side_paths", lambda *a: None)
    model = llama()
    for layer in model.model.layers:
        attn, forward = layer.self_attn, layer.self_attn.forward
        attn.extra = torch.nn.Linear(64, 64)

        def new(hidden_states, forward=forward, attn=attn, **more):
            out, *rest = forward(hidden_states=hidden_states, **more)
            return (out * torch.sigmoid(attn.extra(hidden_states)), *rest)
        attn.forward = new
    d = inspect_model(model, "x")
    assert not d["check"]["ok"] and "extra" in " ".join(d["check"]["wrong"])


def test_functions_know_which_layer_calls_them():
    d = inspect_model(llama(), "x")
    assert code_of(d, "apply_rotary_pos_emb")[1]["by"] == ["self_attn"]
    assert code_of(d, "rotate_half")[1]["by"] == ["self_attn"]          # called by a function that the attention calls


# ---- the same block in several places
def repeated(pick):
    model = llama()
    kept = [model.model.layers[i] for i in pick]
    model.model.layers = torch.nn.ModuleList(kept)
    model.config.num_hidden_layers = len(pick)
    return model, kept


def test_a_block_that_is_in_the_list_twice():
    model, kept = repeated([0, 1, 0, 1])
    d = inspect_model(model, "x")
    assert d["check"]["ok"], d["check"]["wrong"]
    assert d["n"] == 4 and d["runs"] == 1 and d["same"] == [0, 1, 0, 1] and d["repeats"] == "only 2 different ones, each used 2 times"
    assert len(d["groups"]) == 1 and d["groups"][0]["rest"] is None and len(d["code"]["groups"]) == 1
    assert d["size"]["n"] == sum(p.numel() for p in model.parameters()) == sum(d["share"])     # every weight counted once
    assert "only 2 different ones" in fact(d, "Sizes", "Blocks")[0]
    assert any("KV cache" in x for x in d["check"]["said"])
    assert all(a is b for a, b in zip(model.model.layers, kept))                               # the model is as it was


def test_one_block_twice_in_a_row():
    model, _ = repeated([0, 1, 1])
    d = inspect_model(model, "x")
    assert d["check"]["ok"] and d["same"] == [0, 1, 1] and d["repeats"] == "only 2 different ones"


def test_the_model_is_put_back_after_an_error():
    model, kept = repeated([0, 1, 0])
    model.model.norm.forward = lambda x: 1 / 0
    with pytest.raises(RuntimeError):
        inspect_model(model, "x")
    assert all(a is b for a, b in zip(model.model.layers, kept))


def test_blocks_that_differ_are_not_called_repeated():
    d = inspect_model(llama(), "x")
    assert d["same"] is None and d["repeats"] is None


def test_one_block_in_every_place():
    d = inspect_model(repeated([0, 0, 0])[0], "x")
    assert d["check"]["ok"] and d["repeats"] == "only one block, used 3 times"


# ---- the norm of every block
def test_norms_are_those_of_torch():
    model = llama()
    with torch.no_grad():
        model.model.layers[1].mlp.up_proj.weight *= 3
    d = inspect_model(model, "x")
    for block, got in zip(model.model.layers, d["blocks"]):
        every = torch.cat([p.detach().flatten().double() for p in block.parameters()])
        assert got["l1"] == pytest.approx(torch.norm(every, 1).item()) and got["l2"] == pytest.approx(torch.norm(every, 2).item())
        attn = torch.cat([p.detach().flatten().double() for p in block.self_attn.parameters()])
        assert got["l1_parts"]["attn"] == pytest.approx(torch.norm(attn, 1).item())
        assert got["l2_parts"]["attn"] == pytest.approx(torch.norm(attn, 2).item())
        assert sum(got["l1_parts"].values()) == pytest.approx(got["l1"])
        assert got["magnitude"] == pytest.approx(sum(torch.norm(p).item() for p in block.parameters()), rel=1e-5)
        assert sum(got["magnitude_parts"].values()) == pytest.approx(got["magnitude"])
    assert d["blocks"][1]["l1_parts"]["mlp"] > 1.4 * d["blocks"][0]["l1_parts"]["mlp"]


def test_norms_in_half_precision_do_not_overflow():
    model = llama().to(torch.float16)
    with torch.no_grad():
        model.model.layers[0].mlp.up_proj.weight.fill_(100.0)       # the squares do not fit in 16 bits
    got = inspect_model(model, "x")["blocks"][0]
    assert got["l2_parts"]["mlp"] > 100 and got["l1_parts"]["mlp"] > 64 * 128 * 100


def test_no_norm_for_packed_weights():
    from layersmith.view.inspect import _norms
    block = torch.nn.Module()
    block.weight = torch.nn.Parameter(torch.ones(4, dtype=torch.uint8), requires_grad=False)
    assert _norms(block, {})["l1"] is None


def test_magnitude_is_the_norm_of_every_tensor_added_up():
    def calculate_layer_magnitude(layer):
        total_magnitude = 0
        for param in layer.parameters():
            total_magnitude += torch.norm(param).item()
        return total_magnitude
    model = llama()
    got = [b["magnitude"] for b in inspect_model(model, "x")["blocks"]]
    assert got == pytest.approx([calculate_layer_magnitude(b) for b in model.model.layers], rel=1e-5)
