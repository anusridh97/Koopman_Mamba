import pytest
import torch
from koopman_lm.modules.norm import make_norm
from scripts.check_chol_bitwise import identical


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("batch,length,mode", [(8, 2048, 'matched'), (3, 139, 'strided'),
                                               (1, 1, 'zero'), (1, 65, 'signed'), (1, 65, 'extreme')])
def test_exact_rms(batch, length, mode):
    torch.manual_seed(42)
    ref = torch.nn.RMSNorm(1440, eps=1e-5).cuda()
    new = make_norm(1440, 'rmsnorm').cuda()
    assert type(new).__name__ == "MatchedRMSNorm"
    with torch.no_grad():
        ref.weight.normal_()
    new.load_state_dict(ref.state_dict())
    x = torch.randn(batch, length, 1440, device="cuda")
    dy = torch.randn_like(x)
    if mode == 'strided':
        dy = torch.randn(batch, 1440, length, device="cuda").transpose(1, 2)
    if mode == 'zero':
        x.zero_()
    if mode == 'extreme':
        x[:, ::2] *= 1e8
        x[:, 1::2] *= 1e-8
    if mode == 'signed':
        x[..., ::2] = -0.
        dy[..., 1::2] = -0.
    def run(model):
        h = x.detach().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(h)
        if model is new:
            assert type(out.grad_fn).__name__ == "_RMSBackward"
        return out.detach(), *torch.autograd.grad(out, (h, model.weight), dy)
    for k, a, b in zip(('y', 'dx', 'dw'), run(ref), run(new)):
        identical(k, a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_residual_and_norm_share_input():
    # A residual branch contributes to dx before the two RMSNorm terms.
    torch.manual_seed(42)
    ref = torch.nn.RMSNorm(1440, eps=1e-5).cuda()
    new = make_norm(1440, 'rmsnorm').cuda()
    new.load_state_dict(ref.state_dict())
    x = torch.randn(2, 139, 1440, device="cuda")
    dy = torch.randn_like(x)

    def run(model):
        h = x.detach().requires_grad_()
        out = h + model(h)
        return out.detach(), *torch.autograd.grad(out, (h, model.weight), dy)

    for k, a, b in zip(('y', 'dx', 'dw'), run(ref), run(new)):
        identical(k, a, b)
