"""Small versions of the model families people use most: each one has to be drawn in full and pass its own check."""
import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from layersmith import inspect_model

SMALL = dict(
    vocab_size=300, hidden_size=64, n_embd=64, d_model=64, word_embed_proj_dim=64, intermediate_size=96, ffn_dim=96, n_inner=96,
    num_hidden_layers=4, n_layer=4, n_layers=4, num_attention_heads=4, n_head=4, n_heads=4, num_key_value_heads=2, head_dim=16,
    max_position_embeddings=256, n_positions=256, pad_token_id=0, bos_token_id=1, eos_token_id=2, sliding_window=50,
    moe_intermediate_size=32, num_local_experts=4, num_experts=4, n_routed_experts=4, num_experts_per_tok=2, shared_expert_intermediate_size=32,
    num_kv_shared_layers=2, hidden_size_per_layer_input=8, vocab_size_per_layer_input=300, laurel_rank=4)
DEEPSEEK = dict(n_group=1, topk_group=1, num_key_value_heads=4, head_dim=8, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16,
                q_lora_rank=16, kv_lora_rank=8, first_k_dense_replace=1)
MIXED = dict(layer_types=["sliding_attention", "full_attention"] * 2)
FAMILIES = {
    "gpt2": {}, "opt": {}, "gpt_neox": {}, "bloom": {}, "gptj": dict(rotary_dim=16), "falcon": {}, "phi": {}, "phi3": {}, "mamba": {},
    "llama": {}, "mistral": {}, "mixtral": {}, "ministral": {}, "granite": {}, "olmo2": {}, "olmo3": {}, "cohere2": {}, "glm4": {},
    "smollm3": {}, "starcoder2": {}, "stablelm": {}, "qwen2": {}, "qwen2_moe": {}, "qwen3": {}, "qwen3_moe": {}, "gemma": {}, "gemma2": {},
    "gemma3_text": {}, "gemma3n_text": MIXED, "gemma4_text": dict(MIXED, global_head_dim=32), "gpt_oss": MIXED, "deepseek_v2": DEEPSEEK, "deepseek_v3": DEEPSEEK,
    "jetmoe": {}, "afmoe": {},
}


def has(config, key):
    """Can this setting be given? Some are worked out from others, and some differ per block and refuse to be read."""
    fixed = getattr(type(config), key, None)
    if isinstance(fixed, property) and fixed.fset is None:
        return False
    try:
        return hasattr(config, key)
    except Exception:
        return True


@pytest.mark.parametrize("family", FAMILIES)
def test_family_is_drawn_and_checked(family):
    try:
        plain = AutoConfig.for_model(family)
    except ValueError:
        pytest.skip(f"this transformers has no {family}")
    more = FAMILIES[family]
    use = {k: v for k, v in {**SMALL, **more}.items() if has(plain, k)}
    if getattr(plain, "sliding_window", 0) is None and "layer_types" not in more:
        use.pop("sliding_window", None)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(type(plain)(**use)).eval()
    d = inspect_model(model, family)
    assert d["check"]["ok"], d["check"]["wrong"]
    assert sum(len(g["idx"]) for g in d["groups"]) == 4
    adds_up(d, model)
    has_code(d)


def has_code(d):
    """The code of every kind of block is there, and some of it ran."""
    assert len(d["code"]["groups"]) == len(d["groups"])
    for g in d["code"]["groups"]:
        block = next(p for p in g if p["section"] == "block")
        assert block["used"] > 0
        assert any(p["section"] == "attn" for p in g)
        for p in g:
            piece = d["code"]["pieces"][p["key"]]
            assert piece["public"] and piece["text"] and p["used"] <= p["total"]
            assert not p["quiet"] or 1 <= p["quiet"][0] <= p["quiet"][-1] <= piece["text"].count("\n") + 1


def boxes(rows):
    return [x for r in rows for x in (r["d"].get("pair") or [r["d"]]) if x]


def adds_up(d, model):
    """Every parameter is in one box and only one, and the boxes add up to the parts, the blocks and the model."""
    blocks = model.get_submodule(d["path"])
    for g in d["groups"]:
        for key in ("n", "b"):
            total = (g["rest"] or {}).get(key, 0)
            for r in g["rows"]:
                if "rows" in r:
                    label = r["rows"][0]["d"]
                    assert sum(x.get(key, 0) for x in boxes(r["rows"][1:])) + label.get("rest", {}).get(key, 0) == label.get(key, 0)
                    total += label.get(key, 0)
                else:
                    total += r["d"].get(key, 0)
            assert total == g[key]
        assert g["n"] == sum(p.numel() for p in blocks[g["idx"][0]].parameters())
    outside = sum(x.get("n", 0) for x in boxes(d["pre"] + d["post"]))
    assert outside + sum(g["n"] * len(g["idx"]) for g in d["groups"]) == sum(p.numel() for p in model.parameters())
