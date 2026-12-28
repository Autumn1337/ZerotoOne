"""Offline audit of the five model preset budgets and full vs. incremental parity on identical inputs."""

from dataclasses import replace

import torch

from zerotoone.model import KVCache, ZerotoOneForCausalLM, get_preset, list_presets
from zerotoone.model.accounting import format_report, summarize_config
from zerotoone.model.frontier.looped import RecurrentDepthLM
from zerotoone.model.frontier.mtp import compute_mtp_loss


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    print("4K train GFLOPs/token · Memory GiB · Single-seq BF16 KV · W4 includes quant metadata")
    print(
        f"{'Preset':20} {'Total':>10} {'Active':>9}    GFLOPs       W4    KV32K   KV128K   W4+32K  W4+128K     Train  FSDP2/GPU"
    )
    for name in list_presets():
        if name != "tiny_moe_debug":
            report = summarize_config(get_preset(name))
            print(f"{name:22} {format_report(report)}")
    c = get_preset("tiny_debug")
    arms = {
        "Dense": c,
        "ReLU²": replace(c, ffn_type="relu_squared"),
        "Value Residual": replace(c, use_value_residual=True),
        "MoE": get_preset("tiny_moe_debug"),
        "3:1 GDN": replace(c, attn_type="hybrid_gdn", gdn_chunk_size=8),
        "MLA absorbed": replace(c, attn_type="mla"),
        "MTP": replace(c, mtp_depth=2),
        "Looped Core": replace(c, loop_prelude_layers=1, loop_core_layers=2, loop_coda_layers=1),
    }
    ids = torch.randint(c.vocab_size, (1, 25))
    docs = torch.arange(25)[None] // 13
    print(f"\nPyTorch {torch.__version__} · CPU FP32 · 19-token prefill + 6-step decode")
    for name, cfg in arms.items():
        cls = RecurrentDepthLM if cfg.loop_core_layers else ZerotoOneForCausalLM
        model = cls(cfg).eval()
        full, aux, _ = model(ids, docs)
        cache = KVCache.from_config(cfg, 1, ids.size(1), "cpu", torch.float32)
        parts = [model(ids[:, :19], docs[:, :19], cache)[0]]
        for t in range(19, 25):
            parts.append(model(ids[:, t : t + 1], docs[:, t : t + 1], cache)[0])
        err = (torch.cat(parts, 1) - full).abs().max().item()
        if not err < 1e-4 or not torch.isfinite(aux):
            raise RuntimeError(f"{name} incremental verification failed: err={err}, aux_loss={aux}")
        detail = ""
        if cfg.use_moe:
            detail = f"  seq_aux_loss={aux.item():.6f}"
        if cfg.mtp_depth:
            hidden = model.forward_hidden(ids, docs)[0]
            loss = compute_mtp_loss(model, hidden, ids, docs)
            if not torch.isfinite(loss):
                raise RuntimeError("MTP loss is non-finite")
            detail = f"  weighted_2layer_loss={loss.item():.6f}"
        print(f"{name:16} max|Δlogits| = {err:.3e}{detail}")


if __name__ == "__main__":
    main()
