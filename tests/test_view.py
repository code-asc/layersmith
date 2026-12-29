import json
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
    status, item = call(url + "/add", {"name": "small"}, **key)
    assert status == 200 and json.loads(item)["name"] == "small"
    assert len(server.data) == 2


def test_busy_port_is_explained(site):
    from layersmith.view import server as _server
    server, _ = site
    port = server.server_port
    _server._running.clear()
    with pytest.raises(OSError, match="already in use"):
        _server.serve([], {}, None, None, port)
    _server._running[server.key] = server
