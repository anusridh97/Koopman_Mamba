"""Equal-length CUDA prefill with exact scalar checks and bounded live tensors.

Keep independent sequence rows. Compute the unmodified language head at its
original row shape for each prompt. Collect only loss scalars and retrieval
statistics on the host, with one score transfer per length.
"""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from stimuli import probes


def _prefill(model, kind, ids, reset, tail):
    from adapters import hidden

    h = hidden(model, kind, ids, reset=reset)
    if h.ndim != 3 or h.shape[:2] != ids.shape:
        raise ValueError("unexpected backbone output shape")
    # Never keep the full [B, context, width] allocation alive via a view.
    return h[:, -tail:].clone(memory_format=torch.contiguous_format)


def _scalar(model, kind, ids, reset, tail):
    return torch.cat([_prefill(model, kind, row, reset, tail) for row in ids.split(1)])


def _try_prefill(model, kind, ids, reset, tail):
    # Exit the exception scope and release its traceback before retrying.
    try:
        return _prefill(model, kind, ids, reset, tail)
    except torch.cuda.OutOfMemoryError:
        if len(ids) == 1:
            raise
        return None


class Prefill:
    """A worker clears the shape decisions every time model weights change."""

    def __init__(self, args, model):
        self.net = model
        self.kind = args.kind
        self.device = next(model.parameters()).device
        self.budget = args.eval_batch_tokens
        self.cache = getattr(args, "eval_cache", {})
        self.stats = getattr(args, "eval_stats", {})
        self.tokens = 0
        for name in (
            "probe_audit_tokens",
            "probe_mismatches",
            "probe_oom_count",
            "probe_single_tokens",
            "probe_batched_tokens",
            "probe_batches",
        ):
            self.stats[name] = 0
        self.stats["lengths"] = {}

    def width(self, n, reset):
        # SKA can materialize several rank-32 covariance tensors per token.
        cap = min(self.budget, 131072) if self.kind == "ska" else self.budget
        requested = max(1, min(8, cap // n))
        return min(requested, self.cache.get(("cap", n, reset), requested))

    def forward(self, ids, reset):
        """Yield tails for complete original sequences, with no padding."""
        n = ids.shape[1]
        tail = min(256, n)
        i = 0
        while i < len(ids):
            # Use power-of-two shapes for partial groups without padding.
            available = min(len(ids) - i, self.width(n, reset))
            size = 1 << (available.bit_length() - 1)
            x = ids[i : i + size]
            key = ("passed", n, reset, size)
            candidate = _try_prefill(self.net, self.kind, x, reset, tail)
            if candidate is None:
                self.stats["probe_oom_count"] += 1
                self.cache["cap", n, reset] = size // 2
                if x.is_cuda:
                    torch.cuda.empty_cache()
                continue
            if size > 1 and key not in self.cache:
                # The very first group is usable even on failure. Evaluate its
                # reference once, before any candidate result can be published.
                ref = _scalar(self.net, self.kind, x, reset, tail)
                self.stats["probe_audit_tokens"] += n * size
                if candidate.dtype == ref.dtype and torch.equal(candidate, ref):
                    self.cache[key] = True
                else:
                    self.stats["probe_mismatches"] += 1
                    self.cache["cap", n, reset] = 1
                    candidate = ref
                del ref
            size_used = size if size == 1 or key in self.cache else 1
            self.tokens += n * size
            field = "probe_batched_tokens" if size_used > 1 else "probe_single_tokens"
            self.stats[field] += n * size
            self.stats["probe_batches"] += size // size_used
            i += size
            yield from candidate.unbind()
            del candidate

    def groups(self, rows, n, reset):
        """Move one small group of equal-length inputs in a single copy."""
        group = []
        for item in rows:
            group.append(item)
            if len(group) >= self.width(n, reset):
                yield from self._group(group, reset)
                group = []
        if group:
            yield from self._group(group, reset)

    def _group(self, items, reset):
        host = torch.empty(
            (len(items), len(items[0][2])), dtype=torch.long, pin_memory=self.device.type == "cuda"
        )
        np.stack([x for _, _, x in items], out=host.numpy())
        ids = host.to(self.device, non_blocking=True)
        for (doc, op, _), h in zip(items, self.forward(ids, reset), strict=True):
            yield doc, op, h


def _loss(model, h, labels):
    # The scalar evaluator reduces 256 consecutive tokens with one CE call.
    logits = model.lm_head(h).float()
    return torch.stack((F.cross_entropy(logits, labels), torch.isfinite(logits).all()))


def run(args, model, rows, start, stop, lengths, previous, encode):
    from evaluate import NATURAL, position_values

    engine = Prefill(args, model)
    docs = range(2 * start, 2 * stop)
    inputs = rows[docs.start : docs.stop, -lengths[-1] - 1 : -1].astype(np.int64)
    labels = torch.from_numpy(rows[docs.start : docs.stop, -256:].astype(np.int64)).to(
        engine.device, non_blocking=True
    )
    plain = args.reset == "none" and not args.cue and args.records == 8
    results = {}
    losses = {(doc, n): rec["nll"] for doc in docs for n, rec in previous.get(doc, {}).items()}
    for n in lengths:
        before = time.monotonic()
        token_start = engine.tokens
        cached = all(n in previous.get(doc, {}) for doc in docs)
        if plain and cached:
            for doc in docs:
                results[doc, n] = previous[doc][n]
            continue
        need_natural = args.reset != "none" or not cached
        short_refs = {}
        if need_natural:
            for m in sorted({2048, n // 2}):
                # At 2K the normal full forward supplies the short reference.
                if m == n:
                    continue
                missing = (
                    (j, "ref", inputs[j - docs.start, -m:]) for j in docs if (j, m) not in losses
                )
                for j, _, h in engine.groups(missing, m, "none"):
                    short_refs[j, m] = _loss(model, h, labels[j - docs.start])
        details = {}

        def requests():
            for j in docs:
                local = j - docs.start
                x = inputs[local, -n:]
                if need_natural:
                    yield j, "full", x
                    foil = np.concatenate((inputs[local ^ 1, -n : -n // 2], x[-n // 2 :]))
                    yield j, "foil", foil
                depth = (0.05, 0.25, 0.45)[j % 3]
                p, q, codes, lag = probes(x, encode, [args.seed, j], args.records, depth, args.cue)
                details[j] = (depth, lag, codes)
                yield j, "p", p
                yield j, "q", q

        scores = {}
        twin = None
        for j, op, h in engine.groups(requests(), n, args.reset):
            if op in ("full", "foil"):
                scores[j, op] = _loss(model, h, labels[j - docs.start])
            elif op == "p":
                twin = model.lm_head(h[-1:]).float()
            else:
                logits = torch.cat((twin, model.lm_head(h[-1:]).float()))
                scores[j, "hits"] = position_values(logits, details[j][2])
                del logits
                twin = None

        # Host subtraction preserves the scalar evaluator's Python float order.
        values = torch.cat([*short_refs.values(), *scores.values()]).tolist()
        cursor = 0

        def take(count):
            nonlocal cursor
            cursor += count
            *numbers, valid = values[cursor - count : cursor]
            if not valid or not all(map(math.isfinite, numbers)):
                raise FloatingPointError("nonfinite evaluation logits or metric")
            return numbers

        for k in short_refs:
            losses[k] = take(2)[0]
        for j in docs:
            if need_natural:
                full = take(2)[0]
                swap = take(2)[0]
                if args.reset == "none":
                    losses[j, n] = full
                natural = dict(
                    nll=full,
                    half_gain=losses[j, n // 2] - full,
                    short_gain=losses[j, 2048] - full,
                    swap_gain=swap - full,
                )
            else:
                natural = {k: previous[j][n][k] for k in NATURAL}
            acc, both, top1, margin = take(5)
            depth, lag, _ = details[j]
            results[j, n] = dict(
                pair=j // 2,
                doc=j,
                length=n,
                depth=depth,
                lag=lag,
                **natural,
                acc8=acc,
                both=both,
                top1=top1,
                margin=margin,
            )
        if cursor != len(values):
            raise ValueError("extra evaluation scores")
        engine.stats["lengths"][str(n)] = dict(
            seconds=time.monotonic() - before,
            input_tokens=engine.tokens - token_start,
            batch_limit=engine.width(n, args.reset),
        )
    return engine.tokens, results
