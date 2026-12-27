"""Forward-only counters for the guarded Cholesky path.

A block is one (sample, head, time block) after the fixed warm prefix.
A call is one layer forward on one rank, regardless of its batch size.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
import torch.distributed as dist


_active = ContextVar("ska_chol_stats", default=None)


def record_fallback(n_flagged: int, n_total: int) -> None:
    """Consume Python counts from the existing index selection, without a GPU read."""
    counters = _active.get()
    if counters is not None:
        counters.fallback_blocks += n_flagged
        counters.total_blocks += n_total
        counters.fallback_calls += int(n_flagged > 0)
        counters.total_calls += 1


@dataclass
class CholStats:
    fallback_blocks: int = 0
    total_blocks: int = 0
    fallback_calls: int = 0
    total_calls: int = 0

    @contextmanager
    def capture(self):
        """Wrap only step_loss to exclude evaluation and backward recomputation."""
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    def flush(self, device, distributed: bool):
        """Sum counts across ranks once per window, even when local counts are zero."""
        counts = [self.fallback_blocks, self.total_blocks,
                  self.fallback_calls, self.total_calls]
        if distributed:
            packed = torch.tensor(counts, device=device, dtype=torch.int64)
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            counts = packed.tolist()
        self.fallback_blocks = self.total_blocks = 0
        self.fallback_calls = self.total_calls = 0
        return CholStats(*counts)

    def metrics(self):
        return {
            "ska/chol_fallback_blocks": self.fallback_blocks,
            "ska/chol_total_blocks": self.total_blocks,
            "ska/chol_fallback_rate": self.fallback_blocks / max(self.total_blocks, 1),
            "ska/chol_fallback_calls": self.fallback_calls,
            "ska/chol_total_calls": self.total_calls,
            "ska/chol_call_rate": self.fallback_calls / max(self.total_calls, 1),
        }

    def summary(self):
        rates = self.metrics()
        return (f"fallback blocks={self.fallback_blocks}/{self.total_blocks} "
                f"({rates['ska/chol_fallback_rate']:.5%}) "
                f"layer_calls={self.fallback_calls}/{self.total_calls} "
                f"({rates['ska/chol_call_rate']:.3%})")
