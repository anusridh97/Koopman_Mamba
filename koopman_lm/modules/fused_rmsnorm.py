"""FP32 pointwise RMSNorm operations with the original ATen reductions."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rms_fwd(x, weight, inv, y, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    idx = row * width + col
    valid = col < width
    h = tl.load(x + idx, valid, 0.)
    w = tl.load(weight + col, valid, 0.)
    r = tl.load(inv + row)
    tl.store(y + idx, (h * r) * w, valid)


@triton.jit
def _rms_partials(x, weight, inv, dy, dw, dr, dx, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    idx = row * width + col
    valid = col < width
    h = tl.load(x + idx, valid, 0.)
    w = tl.load(weight + col, valid, 0.)
    r = tl.load(inv + row)
    g = tl.load(dy + idx, valid, 0.)
    tl.store(dw + idx, g * (h * r), valid)
    tl.store(dr + idx, (g * w) * h, valid)
    tl.store(dx + idx, (g * w) * r, valid)


def _run(kernel, x, *args):
    width = x.shape[-1]
    kernel[(x.numel() // width,)](x, *args, width, triton.next_power_of_2(width),
                                 enable_fp_fusion=False)


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, inv):
        y = torch.empty_like(x)
        _run(_rms_fwd, x, weight, inv, y)
        ctx.save_for_backward(x, weight, inv)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, inv = ctx.saved_tensors
        if not dy.is_contiguous() or torch.is_grad_enabled():
            # Follow the native layouts for non-contiguous cotangents.
            grad_weight = (dy * (x * inv)).sum((0, 1), keepdim=True).view_as(weight)
            g = dy * weight
            return g * inv, grad_weight, (g * x).sum(-1, keepdim=True)

        dw, dr, dx = (torch.empty_like(x) for _ in range(3))
        _run(_rms_partials, x, weight, inv, dy, dw, dr, dx)
        return dx, dw.sum((0, 1), keepdim=True).view_as(weight), dr.sum(-1, keepdim=True)


class MatchedRMSNorm(torch.nn.RMSNorm):
    def forward(self, x):
        if (x.is_cuda and x.ndim == 3 and x.shape[-1] == 1440 and x.numel()
                and x.numel() < 2**31 and self.normalized_shape == (1440,)
                and self.weight is not None and self.eps is not None
                and x.dtype == self.weight.dtype == torch.float32
                and x.is_contiguous() and self.weight.is_contiguous()
                and x.requires_grad and self.weight.requires_grad
                and torch.is_grad_enabled() and not torch.compiler.is_compiling()):
            with torch.cuda.device(x.device):
                # Keep the two paths to x separate. Folding the gradient
                # through inv into dx changes the order of residual additions.
                inv = x.pow(2).mean(-1, keepdim=True).add_(self.eps).rsqrt()
                return _RMS.apply(x, self.weight, inv)
        return super().forward(x)
