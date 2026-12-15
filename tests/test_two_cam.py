"""ROCm regression checks for two-camera inference, without checkpoint downloads."""

from types import SimpleNamespace

import pytest
import torch

from pi05_fast.rocm_pi05_optim import _install_two_cam_graph, install_lang_token_trim
from pi05_fast.snapflow_pi05 import _resolve_snapflow_pi05_class
from pi05_fast.w4a4.extension import int4_gemm, int4_gemm_glu
from pi05_fast.w4a4.pack import tile_glu_weight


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
    monkeypatch.setenv("PI05_W4A4_FIXED_K", "0")
    monkeypatch.setenv("PI05_W4A4_M576", "0")
    reference = int4_gemm_glu(x, *weights)
    monkeypatch.setenv("PI05_W4A4_M576", "1")
    assert torch.equal(int4_gemm_glu(x, *weights), reference)
    monkeypatch.setenv("PI05_W4A4_FIXED_K", "1")
    assert torch.equal(int4_gemm_glu(x, *weights), reference)
    tiled = [tile_glu_weight(weight) for weight in weights]
    assert torch.equal(int4_gemm_glu(x.unsqueeze(0), *tiled), reference.unsqueeze(0))
    with pytest.raises(RuntimeError, match="tiled GLU"):
        int4_gemm_glu(x[:-1], *tiled)


@pytest.mark.parametrize("packed", [False, True])
@torch.no_grad()
def test_siglip_attention_preserves_camera_and_head_layout(packed):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1151"):
        pytest.skip("needs gfx1151 WMMA")
    from pi05_fast.siglip_attention import _vision_attention

    shape = (2, 256, 3, 16, 72) if packed else (3, 2, 256, 16, 72)
    qkv = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    q, k, v = [t.transpose(1, 2) for t in qkv.unbind(2 if packed else 0)]
    module = SimpleNamespace(training=False)
    result, _ = _vision_attention(module, q, k, v, None, is_causal=False, scaling=72**-0.5, dropout=0.0)
    expected = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    assert result.is_contiguous() and result.dtype == torch.bfloat16
    torch.testing.assert_close(result.float(), expected.transpose(1, 2), rtol=0.01, atol=0.003)

    mask = torch.arange(256, device="cuda")[None, None, None, :] < 128
    masked, _ = _vision_attention(module, q, k, v, mask, is_causal=False, scaling=72**-0.5, dropout=0.0)
    reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(masked, reference.transpose(1, 2))


@pytest.mark.parametrize("k", [2048, 16384])
def test_fixed_k_projection_matches_generic_kernel(monkeypatch, k):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1151"):
        pytest.skip("needs gfx1151 WMMA")
    x = torch.randn(576, k, dtype=torch.float16, device="cuda")
    w = torch.randint(-(2**31), 2**31 - 1, (2048, k // 8 + 4), dtype=torch.int32, device="cuda")
    w[:, k // 8].view(torch.float32).uniform_(0.001, 0.02)
    monkeypatch.setenv("PI05_W4A4_FIXED_K", "0")
    reference = int4_gemm(x, w)
    monkeypatch.setenv("PI05_W4A4_FIXED_K", "1")
    assert torch.equal(int4_gemm(x, w), reference)


@pytest.mark.parametrize("k,n", [(1024, 2560), (2048, 1024), (1024, 8192), (4096, 1024)])
def test_expert_projection_with_frozen_strides(k, n):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1151"):
        pytest.skip("needs gfx1151")
    from pi05_fast.expert_mm import _expert_mm

    x = torch.randn(50, k + 64, device="cuda", dtype=torch.bfloat16)[:, :k]
    if n == 1024:
        w = torch.randn(n, k + 64, device="cuda", dtype=x.dtype)[:, :k].t()
    else:
        w = torch.randn(k, n + (64 if n == 8192 else 0), device="cuda", dtype=x.dtype)[:, :n]
    result = _expert_mm(x, w)
    assert result.dtype == torch.bfloat16
    torch.testing.assert_close(result.float(), x.float() @ w.float(), rtol=0.005, atol=0.005)


def test_expert_pass_only_replaces_frozen_action_projections(monkeypatch):
    from pi05_fast.rocm_antialias import AntiAliasStridePass

    graph = torch.fx.Graph()
    w = graph.get_attr("weight")
    w.meta["val"] = torch.empty(1024, 2560, device="cuda", dtype=torch.bfloat16)
    nodes = []
    for rows, path in [(50, "gemma_expert"), (49, "gemma_expert"), (50, "language_model")]:
        x = graph.placeholder(f"x{len(nodes)}")
        x.meta["val"] = torch.empty(rows, 1024, device="cuda", dtype=torch.bfloat16)
        x.meta["nn_module_stack"] = {"q": (f"root.{path}.model.layers.0.self_attn.q_proj", torch.nn.Linear)}
        nodes.append(graph.call_function(torch.ops.aten.mm.default, (x, w)))

    monkeypatch.setenv("PI05_EXPERT_MM", "0")
    AntiAliasStridePass()(graph)
    assert all(node.target == torch.ops.aten.mm.default for node in nodes)
    monkeypatch.setenv("PI05_EXPERT_MM", "1")
    AntiAliasStridePass(pad_activation=True)(graph)
    graph.lint()
    assert nodes[0].target == torch.ops.pi05.expert_mm.default
    assert all(node.target == torch.ops.aten.mm.default for node in nodes[1:])


@pytest.mark.parametrize("k", [2048, 16384])
def test_fast_quant_matches_reference(monkeypatch, k):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1151"):
        pytest.skip("needs gfx1151 WMMA")
    x = torch.randn(576, k, dtype=torch.float16, device="cuda")
    x[0].zero_()
    x[1].fill_(1)
    w = torch.randint(-(2**31), 2**31 - 1, (256, k // 8 + 4), dtype=torch.int32, device="cuda")
    w[:, k // 8].view(torch.float32).uniform_(0.001, 0.02)
    monkeypatch.setenv("PI05_W4A4_FAST_QUANT", "0")
    reference = int4_gemm(x, w)
    monkeypatch.setenv("PI05_W4A4_FAST_QUANT", "1")
    assert torch.equal(int4_gemm(x, w), reference)


def test_cached_condition_includes_target_time_and_keeps_dynamic_path():
    cls = _resolve_snapflow_pi05_class()
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.gradient_checkpointing_enabled = False
    model.config = SimpleNamespace(min_period=0.004, max_period=4.0, chunk_size=3)
    model.action_in_proj = torch.nn.Linear(4, 8)
    model.time_mlp_in = torch.nn.Linear(8, 8)
    model.time_mlp_out = torch.nn.Linear(8, 8)
    model.target_time_embed_mlp = torch.nn.Sequential(torch.nn.Linear(8, 8))
    model.to(device="cuda", dtype=torch.bfloat16).eval()
    actions = torch.randn(1, 3, 4, device="cuda", dtype=torch.bfloat16)
    one = torch.ones(1, device="cuda")
    ref = model.embed_suffix(actions, one, target_time=one)[3]
    other = model.embed_suffix(actions, one, target_time=one / 2)[3]
    model.cache_1step_condition()
    assert torch.equal(model._condition_1step, ref)
    assert not torch.equal(ref, other)
    assert torch.equal(model.embed_suffix(actions, one, target_time=one / 2)[3], other)
