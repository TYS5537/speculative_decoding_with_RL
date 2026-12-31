"""Validate Qwen3 DSpark checkpoints and adapt full-vocabulary Speculators exports."""

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Draft:
    config: dict
    verify_tokens: int
    from_speculators: bool

    @property
    def block_size(self):
        return self.config["block_size"]


def _native_config(source, target):
    """Use the same output-to-decoder layer mapping as vLLM 0.30 update_dspark."""
    layer = source.get("transformer_layer_config")
    if (source.get("speculators_model_type") != "dspark" or not isinstance(layer, dict)
            or layer.get("model_type") != "qwen3"
            or source.get("architectures") not in (["DSparkDraftModel"], ["Qwen3DSparkModel"])):
        raise ValueError("Expected a Speculators DSpark export with a Qwen3 transformer_layer_config")
    if source.get("sample_from_anchor") is not True:
        raise ValueError("Speculators DSpark requires explicit sample_from_anchor=true")
    if source.get("target_hidden_state_format", "standard") != "standard":
        raise ValueError("Only standard Qwen3 hidden states are supported")
    aux = source.get("aux_hidden_state_layer_ids")
    if not isinstance(aux, list) or not all(type(i) is int and i > 0 for i in aux):
        raise ValueError(f"Expected positive aux_hidden_state_layer_ids, got {aux!r}")
    ids = [i - 1 for i in aux]
    if source.get("target_layer_ids", ids) != ids:
        raise ValueError("Conflicting target_layer_ids and aux_hidden_state_layer_ids")
    # Keep the original architecture and RoPE parameters. Do not carry over the
    # Speculators wrapper, which would cause vLLM to convert the layer IDs twice.
    cfg = dict(layer)
    for key in ("block_size", "sample_from_anchor", "draft_vocab_size", "mask_token_id",
                "markov_rank", "markov_head_type", "enable_confidence_head",
                "confidence_head_with_markov", "target_hidden_size", "dtype", "torch_dtype"):
        if source.get(key) is not None:
            cfg[key] = source[key]
    cfg.update(architectures=["Qwen3DSparkModel"], target_layer_ids=ids,
               eagle_aux_hidden_state_layer_ids=aux, num_target_layers=target["num_hidden_layers"],
               tie_word_embeddings=False)
    cfg.setdefault("target_hidden_size", target["hidden_size"])
    return cfg


def resolve_draft(source, target, verify_tokens=None):
    nested = "speculators_model_type" in source or "transformer_layer_config" in source
    cfg = _native_config(source, target) if nested else source
    if cfg.get("architectures") != ["Qwen3DSparkModel"] or cfg.get("model_type") != "qwen3":
        raise ValueError(f"Expected native Qwen3DSparkModel or Speculators Qwen3 DSpark, "
                         f"got architectures={cfg.get('architectures')!r}, model_type={cfg.get('model_type')!r}")
    if cfg.get("sample_from_anchor", True) is not True:
        raise ValueError("MRV2 DSpark requires sample_from_anchor=true")
    expected = dict(num_hidden_layers=5, markov_rank=256, hidden_size=target["hidden_size"],
                    vocab_size=target["vocab_size"])
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"Draft {key}={cfg.get(key)!r}, expected {value}")
    for key in ("num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size"):
        if type(cfg.get(key)) is not int or cfg[key] <= 0:
            raise ValueError(f"Expected positive integer {key}, got {cfg.get(key)!r}")
    if cfg.get("markov_head_type", "vanilla") != "vanilla":
        raise ValueError("This recipe requires markov_head_type=vanilla")
    if cfg.get("target_hidden_size", target["hidden_size"]) != target["hidden_size"]:
        raise ValueError("Draft target_hidden_size does not match the target")
    if cfg.get("draft_vocab_size", cfg["vocab_size"]) != target["vocab_size"]:
        raise ValueError("Full vocabulary required for this recipe: draft_vocab_size="
                         f"{cfg.get('draft_vocab_size')!r}, target vocab_size={target['vocab_size']}")
    mask = cfg.get("mask_token_id")
    if type(mask) is not int or not 0 <= mask < cfg["vocab_size"]:
        raise ValueError(f"Invalid DSpark mask_token_id={mask!r}")
    ids = cfg.get("target_layer_ids")
    if (not isinstance(ids, list) or len(ids) != 5
            or not all(type(i) is int and 0 <= i < target["num_hidden_layers"] for i in ids)
            or len(set(ids)) != 5):
        raise ValueError(f"Expected five distinct decoder target_layer_ids in range, got {ids!r}")
    block = cfg.get("block_size")
    if type(block) is not int or block <= 0:
        raise ValueError(f"Expected positive integer block_size, got {block!r}")
    if verify_tokens is None:
        verify_tokens = min(7, block)
    if type(verify_tokens) is not int or not 1 <= verify_tokens <= block:
        raise ValueError(f"--verify-tokens must be in [1, {block}] for block_size={block}, got {verify_tokens}")
    return Draft(cfg, verify_tokens, nested)


def check_draft_shapes(cfg, shapes):
    """Read only safetensors headers. Full-vocab exports may share the target embedding/head."""
    hidden, vocab, rank = cfg["hidden_size"], cfg["vocab_size"], cfg["markov_rank"]
    required = {
        "fc.weight": (hidden, len(cfg["target_layer_ids"]) * hidden),
        "norm.weight": (hidden,), "hidden_norm.weight": (hidden,),
        "markov_head.markov_w1.weight": (vocab, rank),
        "markov_head.markov_w2.weight": (vocab, rank),
    }
    if cfg.get("enable_confidence_head"):
        width = hidden + rank if cfg.get("confidence_head_with_markov", True) else hidden
        required.update({"confidence_head.proj.weight": (1, width), "confidence_head.proj.bias": (1,)})
    head = cfg["head_dim"]
    q = cfg["num_attention_heads"] * head
    kv = cfg["num_key_value_heads"] * head
    inner = cfg["intermediate_size"]
    layer = {
        "input_layernorm": (hidden,), "post_attention_layernorm": (hidden,),
        "self_attn.q_proj": (q, hidden), "self_attn.k_proj": (kv, hidden),
        "self_attn.v_proj": (kv, hidden), "self_attn.o_proj": (hidden, q),
        "self_attn.q_norm": (head,), "self_attn.k_norm": (head,),
        "mlp.up_proj": (inner, hidden), "mlp.gate_proj": (inner, hidden),
        "mlp.down_proj": (hidden, inner),
    }
    for i in range(cfg["num_hidden_layers"]):
        required.update({f"layers.{i}.{name}.weight": shape for name, shape in layer.items()})
    for key in ("embed_tokens.weight", "lm_head.weight"):
        if key in shapes:
            required[key] = (vocab, hidden)
    for key, expected in required.items():
        if shapes.get(key) != expected:
            raise ValueError(f"Draft {key}: expected {expected}, got {shapes.get(key, 'missing')}")


def write_runtime_view(source: Path, dest: Path, draft: Draft):
    """Create a new config and link only weights, never changing the user's checkpoint."""
    dest.mkdir(parents=True, exist_ok=False)
    index = source / "model.safetensors.index.json"
    files = {"model.safetensors"}
    if index.is_file():
        files = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        files.add(index.name)
    for name in files:
        if Path(name).name != name or not (name.endswith(".safetensors") or name == index.name):
            raise ValueError(f"Invalid checkpoint file name: {name!r}")
        original = (source / name).resolve(strict=True)
        if not original.is_file():
            raise ValueError(f"Expected a checkpoint file: {original}")
        if dest.drive and dest.drive == original.drive:
            # Offline tests on Windows can run without symbolic link privileges.
            (dest / name).hardlink_to(original)
        else:
            (dest / name).symlink_to(original)
    (dest / "config.json").write_text(json.dumps(draft.config, indent=2) + "\n", encoding="utf-8")
