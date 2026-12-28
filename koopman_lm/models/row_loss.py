"""Preserve the PyTorch 2.8 BF16 log-softmax and FP32 NLL training path."""
import torch
from torch.nn import functional as F


class _TargetNLL(torch.autograd.Function):
    """Keep only the target indices for unweighted, unreduced NLL backward.

    Avoid expanding a full [tokens, vocabulary] copy to FP32 on the way in
    and back to BF16 on the way out. Only one column per row can be nonzero.
    """
    @staticmethod
    def forward(ctx, logp, labels):
        ignored = labels.eq(-100)
        index = labels.masked_fill(ignored, 0).unsqueeze(1)
        ctx.save_for_backward(index, ignored)
        ctx.shape = logp.shape
        selected = logp.gather(1, index).squeeze(1).float()
        return (-selected).masked_fill_(ignored, 0.)

    @staticmethod
    def backward(ctx, grad):
        index, ignored = ctx.saved_tensors
        values = (-grad).masked_fill(ignored, 0.).bfloat16()
        dense = grad.new_zeros(ctx.shape, dtype=torch.bfloat16)
        return dense.scatter_(1, index, values.unsqueeze(1)), None


def token_loss(logits, labels):
    # Limit the specialization to the measured CUDA autocast behavior.
    if (logits.is_cuda and logits.dtype == torch.bfloat16 and logits.requires_grad
            and logits.shape[1] == 128256 and logits.shape[0] >= 1024
            and logits.is_contiguous() and labels.is_contiguous()
            and labels.dtype == torch.long and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and torch.__version__.startswith("2.8.")
            and torch.is_grad_enabled() and not torch.compiler.is_compiling()):
        with torch.autocast("cuda", enabled=False):
            return _TargetNLL.apply(F.log_softmax(logits, dim=1), labels)
    return F.cross_entropy(logits, labels, ignore_index=-100, reduction="none")
