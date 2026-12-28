"""Heterogeneous incremental KV cache; logical length diverges from slot count after SWA wrap."""

import torch
from torch import Tensor

from .config import ModelConfig


class _LayerCache:
    seq_len = 0

    def memory_bytes(self):
        return sum(
            x.numel() * x.element_size() for x in vars(self).values() if isinstance(x, Tensor)
        )

    def reset(self):
        self.seq_len = 0

    def check_truncate(self, new_len):
        if not 0 <= new_len <= self.seq_len:
            raise ValueError("truncate position exceeds cached prefix length")

    def truncate(self, new_len):
        self.check_truncate(new_len)
        self.seq_len = new_len

    def append(self, storage, values):
        start = self.seq_len
        end = start + values.size(-2)
        if end > storage.size(-2):
            raise ValueError("prefix exceeds cache capacity")
        storage[..., start:end, :].copy_(values.detach())
        return storage[..., :end, :]


class FullGQACache(_LayerCache):
    def __init__(
        self, batch_size, n_kv_heads, max_seq_len, head_dim, device="cpu", dtype=torch.float32
    ):
        self.k = torch.empty(
            batch_size, n_kv_heads, max_seq_len, head_dim, device=device, dtype=dtype
        )
        self.v = torch.empty_like(self.k)

    def update(self, k, v):
        keys = self.append(self.k, k)
        values = self.append(self.v, v)
        self.seq_len += k.size(2)
        return keys, values


class RingBufferSWACache(FullGQACache):
    """Single-step reads physical slots directly.

    Multi-step snapshots prior context before overwriting so chunk-start queries still see W keys.
    """

    def __init__(
        self, batch_size, n_kv_heads, window_size, head_dim, device="cpu", dtype=torch.float32
    ):
        super().__init__(batch_size, n_kv_heads, window_size, head_dim, device, dtype)
        self.window_size = window_size
        self.positions = torch.full((batch_size, window_size), -1, device=device, dtype=torch.long)

    @property
    def total_seen(self):
        return self.seq_len

    @property
    def write_pos(self):
        return self.seq_len % self.window_size

    def reset(self):
        super().reset()
        self.positions.fill_(-1)

    def check_truncate(self, new_len):
        super().check_truncate(new_len)
        if self.seq_len > self.window_size and new_len not in (0, self.seq_len):
            raise ValueError(
                "older keys were overwritten in ring cache; replay prefix to roll back"
            )

    def truncate(self, new_len):
        super().truncate(new_len)
        self.positions.masked_fill_(self.positions >= new_len, -1)

    def update(self, k, v):
        t, w = k.size(2), self.window_size
        pos = torch.arange(self.seq_len, self.seq_len + t, device=k.device)
        if t > 1:
            n = min(w, self.seq_len)
            keys = torch.cat((self.k[:, :, :n], k), 2) if n else k
            values = torch.cat((self.v[:, :, :n], v), 2) if n else v
            indices = torch.cat((self.positions[:, :n], pos.expand(k.size(0), -1)), 1)
        # Write each slot at most once to avoid nondeterministic duplicate index writes
        # on long prefills.
        slots = pos[-w:] % w
        self.k.index_copy_(2, slots, k[:, :, -w:].detach())
        self.v.index_copy_(2, slots, v[:, :, -w:].detach())
        self.positions.index_copy_(1, slots, pos[-w:].expand(k.size(0), -1))
        self.seq_len += t
        if t > 1:
            return keys, values, indices
        n = min(w, self.seq_len)
        return self.k[:, :, :n], self.v[:, :, :n], self.positions[:, :n]


class MLALayerCache(_LayerCache):
    """Positional keys cannot be recovered from content latents, so rotated k_r is cached apart."""

    def __init__(self, batch_size, max_seq_len, d_c_kv, d_rope, device="cpu", dtype=torch.float32):
        self.c_kv = torch.empty(batch_size, max_seq_len, d_c_kv, device=device, dtype=dtype)
        self.k_r = torch.empty(batch_size, max_seq_len, d_rope, device=device, dtype=dtype)

    def update(self, c_kv, k_r):
        result = self.append(self.c_kv, c_kv), self.append(self.k_r, k_r)
        self.seq_len += c_kv.size(1)
        return result


class GDNLayerCache(_LayerCache):
    def __init__(
        self, batch_size, n_heads, head_dim, kernel_size, device="cpu", dtype=torch.float32
    ):
        self.state = torch.zeros(
            batch_size, n_heads, head_dim, head_dim, device=device, dtype=torch.float32
        )
        self.conv_state = torch.zeros(
            batch_size, 3 * n_heads * head_dim, kernel_size - 1, device=device, dtype=dtype
        )

    def reset(self):
        super().reset()
        self.state.zero_()
        self.conv_state.zero_()

    def check_truncate(self, new_len):
        raise NotImplementedError(
            "recurrent state cannot be sliced directly; restore from a snapshot or recompute prefix"
        )


class KVCache:
    """Shares doc metadata across layers for packed inference; single-doc tracks length only."""

    def __init__(self, layers):
        self.layers = layers
        # Pure-local stacks keep only window-sized doc history and pure-recurrent stacks
        # keep only the last token, preventing unbounded metadata growth with T.
        capacities = [
            layer.c_kv.size(1) if isinstance(layer, MLALayerCache) else layer.k.size(2)
            for layer in layers
            if isinstance(layer, MLALayerCache) or type(layer) is FullGQACache
        ]
        self.capacity = min(capacities, default=None)
        self.doc_history = self.capacity or max(
            (layer.window_size for layer in layers if isinstance(layer, RingBufferSWACache)),
            default=1,
        )
        self.docs = self.local_pos = None

    @classmethod
    def from_config(cls, config: ModelConfig, batch_size, max_seq_len, device, dtype):
        c = config
        layers = []
        indices = range(c.n_layers)
        if c.loop_core_layers:
            p, r = c.loop_prelude_layers, c.loop_core_layers
            # Weights are shared, not KV: each iteration sees distinct hidden states.
            indices = [
                *range(p),
                *list(range(p, p + r)) * c.loop_default_iters,
                *range(p + r, p + r + c.loop_coda_layers),
            ]
        for i in indices:
            match c.layer_mixer_type(i):
                case "mla":
                    layer = MLALayerCache(
                        batch_size, max_seq_len, c.mla_d_c_kv, c.mla_d_rope, device, dtype
                    )
                case "gdn":
                    layer = GDNLayerCache(
                        batch_size, c.n_heads, c.head_dim, c.gdn_conv_kernel, device, dtype
                    )
                case _:
                    w = c.window(i)
                    factory = RingBufferSWACache if w else FullGQACache
                    layer = factory(
                        batch_size, c.n_kv_heads, w or max_seq_len, c.head_dim, device, dtype
                    )
            layers.append(layer)
        return cls(layers)

    @property
    def seq_len(self):
        return self.layers[0].seq_len

    def reset(self):
        for layer in self.layers:
            layer.reset()
        self.docs = self.local_pos = None

    def truncate(self, new_len):
        # Two-phase check avoids partial truncation if a later recurrent layer rejects it.
        for layer in self.layers:
            layer.check_truncate(new_len)
        for layer in self.layers:
            layer.truncate(new_len)
        if new_len == 0:
            self.docs = self.local_pos = None
        elif self.docs is not None:
            self.docs = self.docs[:, :new_len].clone()
            self.local_pos = self.local_pos[:, :new_len].clone()

    def memory_breakdown(self) -> dict[str, int]:
        sizes = {}
        for layer in self.layers:
            key = type(layer).__name__
            sizes[key] = sizes.get(key, 0) + layer.memory_bytes()
        if self.docs is not None:
            sizes["packed"] = self.docs.nbytes + self.local_pos.nbytes
        return sizes

    def memory_bytes(self) -> int:
        return sum(self.memory_breakdown().values())
