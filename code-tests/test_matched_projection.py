import pytest
import torch

from experimentation.training.repro import enable_determinism
from koopman_lm.modules.seq.aligned import AlignedLinear
from scripts.check_chol_bitwise import identical


def test_linear_fallback():
    original = torch.nn.Linear(16, 23)
    new = AlignedLinear(16, 23)
    new.load_state_dict(original.state_dict())
    x = torch.randn(2, 7, 16)
    identical("fallback", original(x), new(x))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0)
    or not torch.__version__.startswith("2.8.") or torch.version.cuda != "12.8",
    reason="matched Hopper PyTorch 2.8 CUDA 12.8 path",
)
@pytest.mark.parametrize("case", ["matched", "signed", "extreme"])
def test_projection(case):
    enable_determinism(warn_only=True)
    torch.manual_seed(42)
    baseline = torch.nn.Linear(1440, 6061, bias=False, device="cuda")
    new = AlignedLinear(1440, 6061, bias=False, device="cuda")
    new.load_state_dict(baseline.state_dict())
    x = torch.randn(8, 2048, 1440, device="cuda")
    dy = torch.randn(8, 2048, 6061, device="cuda", dtype=torch.bfloat16)
    if case == "signed":
        x[..., ::2] = -0.
        dy[..., 1::2] = -0.
    if case == "extreme":
        x[:, ::2] *= 1e6
        x[:, 1::2] *= 1e-6

    def run(module):
        h = x.detach().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = module(h)
        if module is new:
            from mamba_ssm.ops.triton.ssd_combined import ensure_stride
            xbc = y[..., 2880:6016]
            assert y.stride() == (2048 * 6064, 6064, 1)
            assert ensure_stride(xbc).data_ptr() == xbc.data_ptr()
            assert type(y.grad_fn.next_functions[0][0]).__name__ == "_AlignedBackward"
        return y.detach(), *torch.autograd.grad(y, (h, module.weight), dy)

    failures = []
    for name, a, b in zip(("y", "dx", "dw"), run(baseline), run(new)):
        try:
            identical(name, a, b)
        except AssertionError as error:
            failures.append(str(error))
    assert not failures, failures
