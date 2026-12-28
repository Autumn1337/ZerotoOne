"""Recurrent-depth LM: shares core blocks across iterations and re-injects prelude encodings."""

from dataclasses import replace

import torch
from torch import nn

from ..block import TransformerBlock
from ..initialization import apply_model_init
from ..norm import RMSNorm
from ..transformer import _LanguageModel, prepare_positions


class RecurrentDepthLM(_LanguageModel):
    def __init__(self, config):
        super().__init__(config)
        c = config
        p, r = c.loop_prelude_layers, c.loop_core_layers
        if not r:
            raise ValueError("loop_core_layers must be positive")
        self.prelude = nn.ModuleList(TransformerBlock(c, i) for i in range(p))
        peri = replace(c, norm_placement="peri")
        self.core = nn.ModuleList(TransformerBlock(peri, i) for i in range(p, p + r))
        self.coda = nn.ModuleList(
            TransformerBlock(c, i) for i in range(p + r, p + r + c.loop_coda_layers)
        )
        self.prelude_adapter = nn.Sequential(
            nn.Linear(2 * c.d_model, c.d_model, bias=False), RMSNorm(c.d_model, c.norm_eps)
        )
        apply_model_init(self, c)

    def forward_hidden(
        self,
        input_ids,
        doc_ids=None,
        kv_cache=None,
        *,
        packed_layout=None,
        num_iters=None,
        bptt_window=None,
    ):
        c = self.config
        iters = c.loop_default_iters if num_iters is None else num_iters
        window = c.loop_bptt_window if bptt_window is None else bptt_window
        if iters < 1 or window < 1 or (kv_cache is not None and iters != c.loop_default_iters):
            raise ValueError(
                "num_iters and bptt_window must be > 0, and cached runs must match loop_default_iters"
            )
        positions, docs = prepare_positions(input_ids, doc_ids, packed_layout, kv_cache)
        states = iter(kv_cache.layers) if kv_cache is not None else None
        e = self.embed_tokens(input_ids)
        losses = []
        stats_by_layer = {}
        v0 = None

        def run(blocks, s):
            nonlocal v0
            for block in blocks:
                state = next(states) if states is not None else None
                s, v0, loss, stats = block(s, positions, docs, state, v0)
                # no_grad on early iterations must not sever the prelude's aux-loss graph.
                losses.append(loss)
                if stats is not None:
                    if block in stats_by_layer:
                        stats.expert_counts = (
                            stats.expert_counts + stats_by_layer[block].expert_counts
                        )
                    stats_by_layer[block] = stats
            return s

        e = run(self.prelude, e)
        s = e
        cutoff = max(0, iters - window)
        for i in range(iters):
            if i == cutoff and cutoff:
                s = s.detach()
            # Detach only early iterations while preserving direct gradients into prelude e.
            with torch.set_grad_enabled(torch.is_grad_enabled() and i >= cutoff):
                s = run(self.core, self.prelude_adapter(torch.cat((s, e), -1)))
        s = run(self.coda, s)
        self.latest_moe_stats = list(stats_by_layer.values())
        return self.final_norm(s), torch.stack(losses).sum(), kv_cache

    def forward(
        self,
        input_ids,
        doc_ids=None,
        kv_cache=None,
        *,
        packed_layout=None,
        logits_to_keep=None,
        num_iters=None,
        bptt_window=None,
    ):
        h, aux, cache = self.forward_hidden(
            input_ids,
            doc_ids,
            kv_cache,
            packed_layout=packed_layout,
            num_iters=num_iters,
            bptt_window=bptt_window,
        )
        return self._project_logits(h, aux, cache, logits_to_keep)
