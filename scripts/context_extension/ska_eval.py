"""Memory-efficient exact prefix statistics for the matched SKA evaluation.

Run inside a dedicated, single-device inference subprocess. Keep training,
the dense-value oracle and unmatched configurations on their native routes.
"""

from contextlib import contextmanager
from threading import get_ident

import torch


def _prefix(x, *, lagged):
    """Exclusive Gram or lag prefix in a single contiguous matrix bank.

    The first T rows and last T rows of a T+1 buffer describe exclusive
    and inclusive views. Flattening batch and time for storage costs just
    one extra row in total. Restore [B,T] *before* scanning. After the scan
    clear the first row of every sequence, discarding its predecessor's
    unused final inclusive sum. Never shift the inputs to the scan.
    """
    b, t, h, r = x.shape
    bank = x.new_empty((b * t + 1, h, r, r))
    writes = bank[1:].view(b, t, h, r, r)
    if lagged:
        writes[:, 0].zero_()
        if t > 1:
            torch.mul(x[:, 1:, :, :, None], x[:, :-1, :, None, :], out=writes[:, 1:])
    else:
        torch.mul(x.unsqueeze(-1), x.unsqueeze(-2), out=writes)
    writes.cumsum_(dim=1)
    before = bank[:-1].view_as(writes)
    before[:, 0].zero_()
    return before.flatten(0, 2)


def _forward(x, q, v, ridge, block):
    from koopman_lm.kernels import inverse_cholesky as inv

    # The matched operator uses the same clipped key in both slots. The
    # two triangles have identical products and identical prefix summation
    # order, so averaging them is the identity on finite bounded keys. Keep
    # the two separately rounded diagonal additions from exact_stats.
    gram = _prefix(x, lagged=False)
    # Update only 32 elements per matrix. Two distinct rounded additions
    # are essential for agreement with the reference Cholesky inputs.
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge).add_(1e-4)
    # For small inputs hide the retry flag transfer under the solve. For
    # large inputs avoid a second pass over the factor to mask failures.
    overlap = x.is_cuda and x.shape[0] * x.shape[1] <= 4096
    p = inv.prefix_inverse_factors(gram, overlap=overlap)
    del gram
    # Delay the other large prefix until Cholesky scratch is dead. The
    # unchanged whitened K=1 core never reads G outside of backward.
    lag = _prefix(x, lagged=True)
    y = inv.ska_core_inv_chol(None, lag, None, q.reshape(-1, x.shape[-1], 1), p, 1)
    del p, lag
    return inv.blocked_value_readout(x, y.reshape_as(x), v, block)


def _eligible(x, q, v, ridge, k, readout, chol):
    return (
        not torch.is_grad_enabled()
        and k == 1
        and readout == 64
        and chol == 0
        and ridge == 0.008
        and x.ndim == 4
        and x.shape[-2:] == (8, 32)
        and x.shape[0] > 0
        and 0 < x.shape[1] <= 262144
        and q.shape == x.shape
        and v.shape == (*x.shape[:3], 180)
        and x.dtype == q.dtype == v.dtype == torch.float32
        and x.device == q.device == v.device
    )


@contextmanager
def optimized_ska(enabled, stats, memo):
    """Install a scoped wrapper around SKAModule's lazy inverse-Cholesky import.

    Supply one memo per evaluation worker and a fresh stats dict per shard.
    First use of every layout compares every FP32 readout bit against the
    native implementation. A rejected layout runs only the native path.
    No weights, activations or score tensors enter the memo.
    """
    if not enabled:
        yield
        return
    from koopman_lm.kernels import inverse_cholesky as inv

    original = inv.ska_exact_inverse_cholesky
    owner = get_ident()

    def record(key):
        stats[key] = stats.get(key, 0) + 1

    def apply(x_n, zq_n, v_w, ridge, K, *, readout_block_size=0, chol_block_size=0):
        def native():
            return original(
                x_n,
                zq_n,
                v_w,
                ridge,
                K,
                readout_block_size=readout_block_size,
                chol_block_size=chol_block_size,
            )

        if get_ident() != owner or not _eligible(
            x_n, zq_n, v_w, ridge, K, readout_block_size, chol_block_size
        ):
            return native()
        key = (x_n.device, tuple(x_n.shape), x_n.stride(), zq_n.stride(), v_w.stride())
        verdict = memo.get(key)
        if verdict is False:
            record("ska_reference_calls")
            return native()
        if verdict is None:
            reference = native()
            record("ska_parity_checks")
            try:
                candidate = _forward(x_n, zq_n, v_w, ridge, readout_block_size)
                same = torch.equal(candidate.view(torch.int32), reference.view(torch.int32))
            except torch.cuda.OutOfMemoryError:
                # Only the optional dual evaluation failed. A subsequent
                # ordinary forward OOM is handled by the outer batch policy.
                same = False
            memo[key] = same
            if not same:
                record("ska_parity_fallbacks")
            record("ska_reference_calls")
            return reference
        record("ska_optimized_calls")
        return _forward(x_n, zq_n, v_w, ridge, readout_block_size)

    inv.ska_exact_inverse_cholesky = apply
    try:
        yield
    finally:
        inv.ska_exact_inverse_cholesky = original
