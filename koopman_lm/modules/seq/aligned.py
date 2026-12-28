"""Let Mamba reuse the projected xBC slice without three stride repairs."""
import torch


class _Aligned(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        # The operator still writes 6061 values per row. Only the physical
        # pitch changes so causal_conv1d can read xBC directly in both passes.
        view = x.new_empty((x.size(0), 6064))[:, :6061]
        torch.mm(x, w.t(), out=view)
        return view

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        # Keep the native contiguous adjoint. Changing its leading dimension
        # can change weight-gradient rounding on the tested CUDA stack.
        return dy.mm(w), dy.t().mm(x)


class AlignedLinear(torch.nn.Linear):
    def forward(self, x):
        if (self.training and x.is_cuda and x.shape == (8, 2048, 1440)
                and self.weight.shape == (6061, 1440) and self.bias is None
                and x.dtype == self.weight.dtype == torch.float32
                and torch.__version__.startswith("2.8.") and torch.version.cuda == "12.8"
                and torch.cuda.get_device_capability(x.device) == (9, 0)
                and x.is_contiguous() and self.weight.is_contiguous()
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and torch.is_grad_enabled() and not torch.compiler.is_compiling()):
            with torch.autocast("cuda", enabled=False):
                y = _Aligned.apply(x.view(-1, 1440).bfloat16(), self.weight.bfloat16())
                return y.view(8, 2048, 6061)
        return super().forward(x)
