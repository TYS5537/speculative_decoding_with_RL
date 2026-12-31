"""Run one CPU DSpark training step on synthetic features, without checkpoints."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "verl-SpeCo"), str(ROOT / "verl")]

from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    config = DSparkConfig(
        hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=32,
        num_target_layers=4, num_context_layers=2, target_hidden_size=8,
        target_num_hidden_layers=4, target_layer_ids=[1, 3], mask_token_id=31,
        block_size=4, num_anchors=2, markov_rank=4, markov_head_type="vanilla",
    )
    model = DSparkTrainingModel(
        draft_model=DSparkDraftModel(config), block_size=config.block_size,
        num_anchors=config.num_anchors, distribution_loss_impl="eager",
    ).cpu().train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=1e-3)
    before = [p.detach().clone() for p in params]

    # Synthetic token IDs, two target feature layers and the final target state.
    ids = torch.randint(1, config.mask_token_id, (2, 16))
    mask = torch.ones_like(ids, dtype=torch.float32)
    mask[:, :4] = 0
    shape = (*ids.shape, config.target_hidden_size)
    loss, *_, stats = model(
        input_ids=ids, loss_mask=mask,
        hidden_states_list=[torch.randn(shape) for _ in config.target_layer_ids],
        target_last_hidden_states=torch.randn(shape),
        lm_head_weight=torch.randn(config.vocab_size, config.target_hidden_size),
    )
    if not torch.isfinite(loss) or any(
        stats[f"{name}_weighted_token_count"] <= 0 for name in ("ce", "l1")
    ):
        raise RuntimeError("Non-finite loss or missing CE/L1 supervision")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
    if norm <= 0:
        raise RuntimeError("Zero gradient")
    optimizer.step()
    if not all(torch.isfinite(p).all() for p in params):
        raise RuntimeError("Non-finite parameter after Adam step")
    changed = sum((p != old).sum().item() for p, old in zip(params, before))
    if not changed:
        raise RuntimeError("No trainable parameters changed")
    print(f"PASS DSpark CPU (synthetic) torch={torch.__version__} loss={loss.item():.6f} "
          f"grad_norm={norm.item():.6f} changed={changed}/{sum(p.numel() for p in params)}")


if __name__ == "__main__":
    main()
