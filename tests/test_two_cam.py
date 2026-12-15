"""ROCm regression checks for two-camera inference, without checkpoint downloads."""

from types import SimpleNamespace

import pytest
import torch

from pi05_fast.rocm_pi05_optim import _install_two_cam_graph, install_lang_token_trim
from pi05_fast.w4a4.extension import int4_gemm_glu


pytestmark = pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="needs ROCm")


def test_graph_refreshes_inputs_and_preserves_queued_actions(monkeypatch):
    draws = iter((1.0, 2.0))

    def step(images, img_masks, tokens, masks, noise):
        return noise + sum(im * mask for im, mask in zip(images, img_masks)) + (tokens * masks).sum()

    def fallback(images, img_masks, tokens, masks, noise, **kwargs):
        assert tokens.shape[1] == 200
        return step(images, img_masks, tokens, masks, noise)

    model = SimpleNamespace(
        config=SimpleNamespace(chunk_size=1, max_action_dim=1),
        sample_noise=lambda shape, device: torch.full(shape, next(draws), device=device),
        sample_actions_1step=step,
        sample_actions=fallback,
    )
    monkeypatch.setenv("PI05_LANG_TOKENS", "64")
    _install_two_cam_graph(model)
    install_lang_token_trim(model)
    images = [torch.ones(1, device="cuda") for _ in range(2)]
    img_masks = [torch.ones(1, dtype=torch.bool, device="cuda") for _ in images]
    tokens = torch.ones(1, 200, dtype=torch.long, device="cuda")
    masks = torch.zeros_like(tokens, dtype=torch.bool)
    noise = torch.zeros(1, 1, 1, device="cuda")
    args = images, img_masks, tokens, masks
    first = model.sample_actions(*args, noise=noise)
    expected = step(*args, noise=noise)
    images[1].fill_(5)
    img_masks[0].fill_(False)
    tokens[:, 0] = 4
    noise.fill_(7)
    for length in (52, 65, 32):
        masks[:] = torch.arange(200, device="cuda") < length
        assert torch.equal(model.sample_actions(*args, noise=noise), step(*args, noise=noise))
    assert torch.equal(first, expected)
    assert not torch.equal(model.sample_actions(*args), model.sample_actions(*args))


def test_glu_576_matches_generic_kernel(monkeypatch):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1151"):
        pytest.skip("needs gfx1151 WMMA")
    x = torch.randn(576, 2048, dtype=torch.float16, device="cuda")
    weights = [
        torch.randint(-(2**31), 2**31 - 1, (16384, 260), dtype=torch.int32, device="cuda")
        for _ in range(2)
    ]
    for weight in weights:
        weight[:, 256].view(torch.float32).uniform_(0.001, 0.02)
    monkeypatch.setenv("PI05_W4A4_M576", "0")
    reference = int4_gemm_glu(x, *weights)
    monkeypatch.setenv("PI05_W4A4_M576", "1")
    assert torch.equal(int4_gemm_glu(x, *weights), reference)
