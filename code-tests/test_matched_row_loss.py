import pytest
import torch
from koopman_lm.models.row_loss import token_loss
from scripts.check_chol_bitwise import identical


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("batch,length,mode", [(8, 2048, 'matched'), (1, 1025, 'weighted'),
                                               (1, 1024, 'ignored'), (1, 7, 'small'),
                                               (1, 1024, 'zero_weights'), (1, 1024, 'extreme')])
def test_exact_weighted_ce(batch, length, mode):
    torch.manual_seed(42)
    n, width, vocab = batch * length, 1440, 128256
    x = torch.randn(n, width, device='cuda')
    p = torch.randn(vocab, width, device='cuda') * 0.02
    target = torch.randint(vocab, (n,), device='cuda')
    weights = torch.ones(n, device='cuda')
    if mode == 'weighted':
        weights.uniform_()
        weights[::7] = 0
        target[::11] = -100
    if mode == 'ignored':
        target.fill_(-100)
    if mode == 'zero_weights':
        weights.zero_()
    if mode == 'extreme':
        x[::2] *= 1e6
        x[1::2] = -0.
    dy = torch.tensor(-0.25, device='cuda')
    def run(fast):
        h, w = [t.detach().requires_grad_() for t in (x, p)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = torch.nn.functional.linear(h, w)
            ce = (token_loss(scores, target) if fast else
                  torch.nn.functional.cross_entropy(scores, target, reduction="none", ignore_index=-100))
            if fast and n >= 1024:
                assert type(ce.grad_fn).__name__ == '_TargetNLLBackward'
            weight = weights * (target != -100).to(ce.dtype)
            loss = (ce * weight).sum() / weight.sum().clamp(min=1.)
        return ce.detach(), loss.detach(), *torch.autograd.grad(loss, (scores, h, w), dy)
    for k, a, b in zip(('ce', 'loss', 'dscores', 'dx', 'dw'), run(False), run(True)):
        identical(k, a, b)
