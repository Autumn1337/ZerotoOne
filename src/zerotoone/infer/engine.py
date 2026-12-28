"""Single-request incremental inference. The first token counts toward prefill; decode TPS excludes it."""

import codecs
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from threading import Event, Thread
from time import perf_counter

import torch

from zerotoone.eval.cloze import _prefix
from zerotoone.model import KVCache
from zerotoone.model.cache import GDNLayerCache, RingBufferSWACache

from .quant import QuantizedKVCache


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    stop_token_ids: tuple[int, ...] = ()
    prefill_chunk_size: int = 512

    def __post_init__(self):
        if self.max_new_tokens < 0 or self.prefill_chunk_size <= 0:
            raise ValueError("max_new_tokens must be non-negative and prefill_chunk_size must be positive")
        if not 0 < self.top_p <= 1 or not 0 <= self.min_p <= 1:
            raise ValueError("top_p must be in (0, 1] and min_p must be in [0, 1]")
        if not (0 <= self.temperature < math.inf and 0 < self.repetition_penalty < math.inf):
            raise ValueError("temperature must be non-negative and repetition_penalty must be positive")


@dataclass
class InferenceMetrics:
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    decode_ms: float
    total_ms: float
    prefill_tps: float
    decode_tps: float
    peak_memory_mib: float
    kv_cache_mib: float
    accepted_draft_tokens: int = 0
    total_draft_tokens: int = 0

    @property
    def acceptance_rate(self):
        return (
            self.accepted_draft_tokens / self.total_draft_tokens if self.total_draft_tokens else 0.0
        )


def _peak_rss():
    if sys.platform == "win32":
        from ctypes import c_size_t, sizeof, windll

        # PROCESS_MEMORY_COUNTERS begins with two DWORDs followed by PeakWorkingSetSize.
        counts = (c_size_t * 10)()
        handle = windll.kernel32.GetCurrentProcess()
        if not windll.psapi.GetProcessMemoryInfo(handle, counts, sizeof(counts)):
            raise OSError("Failed to read process memory info")
        return counts[8 // sizeof(c_size_t)]
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


class _Timer:
    """Uses allocator peak on CUDA, polled active allocations on MPS, and process peak RSS on CPU."""

    def __init__(self, device):
        self.device = device
        self.peak = self.kv_bytes = 0
        self.first = None
        self.accepted = self.proposed = 0
        self._sync()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        self.start = perf_counter()

    def __enter__(self):
        if self.device.type == "mps":
            # MPS lacks a resettable CUDA-style peak watermark; poll between steps to capture transient dequant buffers.
            self.done = Event()

            def sample_memory():
                while not self.done.wait(0.002):
                    self.sample()

            self.monitor = Thread(target=sample_memory, daemon=True)
            self.monitor.start()
            self.start = perf_counter()
        return self

    def __exit__(self, *exc):
        if self.device.type == "mps":
            self.done.set()
            self.monitor.join()

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()
            self.sample()

    def sample(self):
        if self.device.type == "mps":
            self.peak = max(self.peak, torch.mps.current_allocated_memory())

    def first_token(self):
        self._sync()
        self.first = perf_counter()

    def finish(self, prompt, generated, kv_bytes):
        self._sync()
        end = perf_counter()
        first = self.first or end
        prefill = first - self.start if self.first is not None else 0.0
        decode = end - first if generated > 1 else 0.0
        if self.device.type == "cuda":
            self.peak = torch.cuda.max_memory_allocated(self.device)
        elif self.device.type == "cpu":
            self.peak = _peak_rss()
        return InferenceMetrics(
            prompt,
            generated,
            prefill * 1000,
            decode * 1000,
            (end - self.start) * 1000,
            prompt / prefill if prefill else 0,
            (generated - 1) / decode if decode else 0,
            self.peak / 2**20,
            kv_bytes / 2**20,
            self.accepted,
            self.proposed,
        )


def _distribution(logits, history, config):
    """Greedy returns the argmax token ID; sampling returns truncated, renormalized FP32 probabilities."""
    if config.repetition_penalty != 1:
        logits = logits.float().clone()
        ids = torch.tensor(list(set(history)), device=logits.device)
        seen = logits[ids]
        r = config.repetition_penalty
        logits[ids] = torch.where(seen < 0, seen * r, seen / r)
    if not config.temperature:
        return int(logits.argmax())
    scores = logits.float()
    p = ((scores - scores.max()) / config.temperature).softmax(0)
    if config.min_p:
        p = p.masked_fill(p < config.min_p * p.max(), 0)
        p = p / p.sum()
    if config.top_p < 1:
        values, indices = p.sort(descending=True)
        remove = values.cumsum(0) - values >= config.top_p
        p = p.scatter(0, indices, values.masked_fill(remove, 0))
        p = p / p.sum()
    return p


def _draw(p):
    return p if isinstance(p, int) else int(torch.multinomial(p, 1))


def _verify(p, q, token):
    """Accepts with mass min(p, q) and resamples from normalized (p - q)_+ on rejection."""
    if isinstance(p, int):
        return token == p, p
    if torch.rand((), device=p.device) < p[token] / q[token]:
        return True, token
    return False, _draw((p - q).clamp_min_(0))


class _Checkpoint:
    """Snapshot only ring-buffer slots and recurrent states about to be overwritten; global layers truncate directly."""

    def __init__(self, cache, length):
        self.cache, self.start = cache, cache.seq_len
        self.rings, self.recurrent = [], []
        self.replay = False
        for layer in cache.layers:
            if isinstance(layer, RingBufferSWACache) and self.start + length > layer.window_size:
                w = layer.window_size
                self.replay |= length > w
                slots = (
                    torch.arange(self.start, self.start + min(length, w), device=layer.k.device) % w
                )
                tensors = [layer.k, layer.v]
                if hasattr(layer, "k_scale"):
                    tensors.extend((layer.k_scale, layer.v_scale))
                saved = [(x, x.index_select(2, slots)) for x in tensors]
                self.rings.append((layer, slots, layer.positions.index_select(1, slots), saved))
            elif isinstance(layer, GDNLayerCache):
                self.replay = True
                self.recurrent.append((layer, layer.state.clone(), layer.conv_state.clone()))

    def rewind(self, end):
        """Return restored prefix length. If slots wrapped or GDN is present, callers replay only accepted tokens."""
        if end == self.cache.seq_len:
            return end
        if self.replay:
            end = self.start
        keep = end - self.start
        for layer, slots, pos, saved in self.rings:
            layer.positions.index_copy_(1, slots[keep:], pos[:, keep:])
            for x, old in saved:
                x.index_copy_(2, slots[keep:], old[:, :, keep:])
            layer.seq_len = end
        for layer, state, conv in self.recurrent:
            layer.state.copy_(state)
            layer.conv_state.copy_(conv)
            layer.seq_len = end
        if self.recurrent:
            for layer in self.cache.layers:
                if not isinstance(layer, GDNLayerCache):
                    layer.truncate(end)
        else:
            self.cache.truncate(end)
        return end


class _MTP:
    """At depth d, position t consumes token t+d. Each head keeps the trailing hidden state awaiting its next token."""

    def __init__(self, model, depth, cache_factory):
        self.model = model
        self.heads = list(model.mtp_modules[:depth])
        self.caches = []
        self.pending = [None] * len(self.heads)
        c = model.config
        for i in range(len(self.heads)):
            glob = c.is_global_layer(c.n_layers + i)
            config = replace(
                c, n_layers=1, local_global_ratio=0 if glob else 1, n_dense_first_layers=0
            )
            self.caches.append(cache_factory(config))

    def _join(self, i, h):
        tail = self.pending[i]
        return h if tail is None else torch.cat((tail, h), 1)

    def prefill(self, h, ids):
        for i, head in enumerate(self.heads):
            h = self._join(i, h)
            self.pending[i] = h[:, -1:].clone()
            if h.size(1) == 1:
                break
            state = self.caches[i].layers[0]
            x = self.model.embed_tokens(ids[:, -(h.size(1) - 1) :])
            pos = torch.arange(state.seq_len, state.seq_len + x.size(1), device=x.device)[None]
            h = head(h[:, :-1], x, pos, cache=state)[0]

    def propose(self, h, ids, count, sample):
        self.steps = []
        proposals = []
        for i, head in enumerate(self.heads[:count]):
            prev = self._join(i, h)
            x = torch.tensor([ids[-prev.size(1) :]], device=h.device)
            cache = self.caches[i]
            self.steps.append((_Checkpoint(cache, prev.size(1)), prev, x))
            h, logits = head.draft_step(prev, x, self.model, cache.layers[0])
            q = sample(logits[0, -1], ids)
            ids.append(_draw(q))
            proposals.append((ids[-1], q))
        return proposals

    def commit(self, length):
        previous = self.caches[0].seq_len
        for i, (checkpoint, prev, x) in enumerate(self.steps):
            cache = checkpoint.cache
            end = min(cache.seq_len, max(0, length - i - 1))
            start = checkpoint.rewind(end)
            if start < end:
                n = end - start
                self.heads[i].draft_step(prev[:, :n], x[:, :n], self.model, cache.layers[0])
            self.pending[i] = prev[:, end - checkpoint.start : previous - checkpoint.start].clone()
            previous = end
        self.steps.clear()


class LocalInferenceEngine:
    """Single-sequence inference engine. Each call owns a fresh cache and defaults to the model's device and dtype."""

    def __init__(self, model, tokenizer, *, device=None, dtype=None, kv_quant_bits=None):
        if kv_quant_bits not in (None, 8):
            raise ValueError("kv_quant_bits must be None or 8")
        self.model = model.to(device=device, dtype=dtype).eval()
        self.tokenizer = tokenizer
        self.device = model.embed_tokens.weight.device
        self.dtype = model.embed_tokens.weight.dtype
        self.cache_cls = QuantizedKVCache if kv_quant_bits else KVCache
        if tokenizer.vocab_size > model.config.vocab_size:
            raise ValueError("Model vocab_size is smaller than tokenizer vocab_size")

    def new_cache(self, capacity, config=None):
        return self.cache_cls.from_config(
            config or self.model.config, 1, capacity, self.device, self.dtype
        )

    @torch.inference_mode()
    def _tokens(self, prefix, config, timer, *, draft_model=None, depth=0):
        if not config.max_new_tokens:
            return
        limit = len(prefix) + config.max_new_tokens
        cache = self.new_cache(limit)
        caches = [cache]
        mtp = None
        if draft_model is not None:
            draft_cache = self.new_cache(limit, draft_model.config)
            caches.append(draft_cache)
        elif depth:
            mtp = _MTP(self.model, depth, lambda c: self.new_cache(limit, c))
            caches.extend(mtp.caches)
        timer.kv_bytes = sum(c.memory_bytes() for c in caches)
        stop = {*config.stop_token_ids, self.tokenizer.eos_id}
        history = prefix.copy()
        vocab = self.tokenizer.vocab_size

        def sample(logits, ids):
            return _distribution(logits[:vocab], ids, config)

        def inputs(ids):
            return torch.tensor([ids], device=self.device)

        for chunk in inputs(prefix).split(config.prefill_chunk_size, 1):
            hidden = self.model.forward_hidden(chunk, kv_cache=cache)[0]
            if mtp:
                mtp.prefill(hidden, chunk)
            if draft_model is not None:
                draft_model.forward_hidden(chunk, kv_cache=draft_cache)
            timer.sample()
        token = _draw(sample(self.model.lm_head(hidden[:, -1:])[0, 0], history))
        timer.first_token()
        hidden = hidden.new_empty(1, 0, hidden.size(-1))
        while len(history) < limit and token not in stop:
            history.append(token)
            yield token
            if len(history) == limit:
                break
            if not depth:
                logits = self.model(inputs([token]), kv_cache=cache, logits_to_keep=1)[0]
                token = _draw(sample(logits[0, -1], history))
                timer.sample()
                continue

            count = min(depth, limit - len(history))
            ids = history.copy()
            if mtp:
                proposals = mtp.propose(hidden, ids, count, sample)
            else:
                draft_mark = _Checkpoint(draft_cache, len(ids) - draft_cache.seq_len + count - 1)
                proposals = []
                for _ in range(count):
                    logits = draft_model(
                        inputs(ids[draft_cache.seq_len :]), kv_cache=draft_cache, logits_to_keep=1
                    )[0]
                    q = sample(logits[0, -1], ids)
                    ids.append(_draw(q))
                    proposals.append((ids[-1], q))
            timer.proposed += len(proposals)
            mark = _Checkpoint(cache, count + 1)
            block = inputs(ids[cache.seq_len :])
            hidden = self.model.forward_hidden(block, kv_cache=cache)[0]
            logits = self.model.lm_head(hidden)[0]
            timer.sample()
            for i, (draft, q) in enumerate(proposals):
                accepted, token = _verify(sample(logits[i], history), q, draft)
                if not accepted:
                    end = len(history)
                    start = mark.rewind(end)
                    hidden = hidden[:, : end - mark.start]
                    if start < end:
                        replay = inputs(history[start:])
                        hidden = self.model.forward_hidden(replay, kv_cache=cache)[0]
                    if draft_model is not None:
                        draft_mark.rewind(end)
                    break
                timer.accepted += 1
                if token in stop:
                    return
                history.append(token)
                yield token
                if len(history) == limit:
                    return
            else:
                token = _draw(sample(logits[-1], history))
            if mtp:
                mtp.commit(len(history))

    def stream_generate(self, prompt, config=GenerationConfig()) -> Iterator[str]:
        """Stream newly generated text only, merging UTF-8 byte fragments across tokens and flushing incomplete bytes at EOS."""
        prefix = _prefix(self.tokenizer, prompt)
        tokens = self._tokens(prefix, config, _Timer(self.device))
        if not hasattr(self.tokenizer, "decode_token_bytes"):
            for token in tokens:
                yield self.tokenizer.decode([token])
            return
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        for token in tokens:
            if text := decoder.decode(self.tokenizer.decode_token_bytes(token)):
                yield text
        if tail := decoder.decode(b"", final=True):
            yield tail

    def _generate(self, prompt, config, **kwargs):
        prefix = _prefix(self.tokenizer, prompt)
        with _Timer(self.device) as timer:
            ids = list(self._tokens(prefix, config, timer, **kwargs))
            metrics = timer.finish(len(prefix), len(ids), timer.kv_bytes)
        return self.tokenizer.decode(ids), metrics

    def generate(self, prompt, config=GenerationConfig()) -> tuple[str, InferenceMetrics]:
        return self._generate(prompt, config)

    def generate_speculative(
        self, prompt, config=GenerationConfig(), *, draft_model=None, draft_tokens=None
    ) -> tuple[str, InferenceMetrics]:
        """Start from one target-model token, verify draft blocks each round, and draw a bonus token when all accept."""
        if draft_model is None:
            heads = len(getattr(self.model, "mtp_modules", ()))
            if not heads:
                raise ValueError("Requires MTP heads or draft_model")
            depth = heads if draft_tokens is None else min(heads, draft_tokens)
        else:
            if draft_model.config.vocab_size < self.tokenizer.vocab_size:
                raise ValueError("Draft model vocab_size cannot cover the tokenizer")
            draft_model = draft_model.to(device=self.device, dtype=self.dtype).eval()
            depth = 4 if draft_tokens is None else draft_tokens
        if depth <= 0:
            raise ValueError("draft_tokens must be positive")
        return self._generate(prompt, config, draft_model=draft_model, depth=depth)
