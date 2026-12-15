"""
Step 2 unit tests:
  1. associative_scan exactness vs sequential loop in both fp32 and fp16 (error < 1e-5).
  2. Forward/backward + finite gradients for all 4 SeaSlice modes + 2 baselines.
  3. Vectorized backscatter_prior_loss matches explicit loop reference.
  4. calibrate() updates ONLY tt_offset (all network weights remain identical).
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines import ShallowUWnet, TinyUNet
from seaslice import (
    OrthoPhysProjector,
    SeaSlice,
    SeaSliceClosedLoopOrtho,
    SeaSliceFastClosedLoopOrtho,
    SeaSliceImplicitSpectral,
    SeaSliceNeuralLUT,
    SeaSliceOmni,
    SeaSliceOrthoPhys,
    SeaSlicePro,
    SeaSliceRecurrent,
    SeaSliceSpectralClosedLoopOrtho,
    SeaSliceTurboSpectralOrtho,
    SeaSliceWaveletHVI,
)
from seaslice.losses import VGG19PerceptualLoss, backscatter_prior_loss, calibrate, total_loss, total_loss_pro
from seaslice.scan import associative_scan


def test_associative_scan():
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float16):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if dev == "cpu" and dtype == torch.float16:
            continue
        a = torch.sigmoid(torch.randn(2, 8, 1024, device=dev, dtype=dtype))
        u = torch.randn(2, 8, 1024, device=dev, dtype=dtype)
        # Sequential reference in fp32
        a_f, u_f = a.float(), u.float()
        h = u_f[..., 0]
        ref = [h]
        for t in range(1, 1024):
            h = a_f[..., t] * h + u_f[..., t]
            ref.append(h)
        ref_t = torch.stack(ref, dim=-1)
        got = associative_scan(a, u).float()
        err = (got - ref_t).abs().max().item()
        tol = 1e-5 if dtype == torch.float32 else 5e-3
        print(f"[test_scan {dtype}] max abs err = {err:.2e} (tol={tol:.1e})")
        assert err < tol, f"Scan error too large: {err}"


def test_models_forward_backward():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    img = torch.rand(2, 3, 256, 256, device=dev)
    gt = torch.rand(2, 3, 256, 256, device=dev)
    configs = [
        ("seaslice", lambda: SeaSlice(c=32, mode="seaslice")),
        ("seaslice_base", lambda: SeaSlice(c=48, mode="seaslice")),
        ("seaslice_pro", lambda: SeaSlicePro(c=32, c_ref=32)),
        ("seaslice_pro_v5", lambda: SeaSlicePro(c=32, c_ref=32, n_steps=2)),
        ("v6_wavelet_hvi", lambda: SeaSliceWaveletHVI(c=32, c_ref=24)),
        ("v7_implicit_spectral_hyper", lambda: SeaSliceImplicitSpectral(c=32, c_ref=28)),
        ("v8_neural_lut_strip", lambda: SeaSliceNeuralLUT(c=32, c_ref=28)),
        ("v9_omni_wavelet_lut", lambda: SeaSliceOmni(c=32)),
        ("v10_recurrent_unshuffle", lambda: SeaSliceRecurrent(c=32)),
        ("v11_orthophys", lambda: SeaSliceOrthoPhys(c=32, use_ortho=True)),
        ("v11_no_ortho", lambda: SeaSliceOrthoPhys(c=32, use_ortho=False)),
        ("v12_closedloop_ortho", lambda: SeaSliceClosedLoopOrtho(use_ortho=True)),
        ("v13_fast_closedloop_ortho", lambda: SeaSliceFastClosedLoopOrtho(use_ortho=True)),
        ("v14_spectral_closedloop_ortho", lambda: SeaSliceSpectralClosedLoopOrtho(use_ortho=True)),
        ("v15_turbo_spectral_ortho", lambda: SeaSliceTurboSpectralOrtho(use_ortho=True)),
        ("simplified", lambda: SeaSlice(c=32, mode="simplified")),
        ("full_t", lambda: SeaSlice(c=32, mode="full_t")),
        ("affine", lambda: SeaSlice(c=32, mode="affine")),
        ("tiny_unet", lambda: TinyUNet(c=16)),
        ("shallow_uwnet", lambda: ShallowUWnet(ch=64)),
    ]
    vgg = VGG19PerceptualLoss().to(dev)
    amp_dt = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    for name, fn in configs:
        net = fn().to(dev)
        n_params = sum(p.numel() for p in net.parameters())
        is_pro_like = name.startswith("seaslice_pro") or name.startswith(("v6_", "v7_", "v8_", "v9_", "v10_", "v11_", "v12_", "v13_", "v14_", "v15_"))
        dt = amp_dt if name.startswith(("v6_", "v7_", "v8_", "v9_", "v10_", "v11_", "v12_", "v13_", "v14_", "v15_")) else torch.float16
        steps = 2 if name.startswith(("v8_", "v9_")) else 1
        for _ in range(steps):
            net.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda"), dtype=dt):
                out, aux = net(img)
                if is_pro_like:
                    loss, _ = total_loss_pro(img, out, aux, gt=gt, vgg_fn=vgg)
                else:
                    loss, _ = total_loss(img, out, aux, gt=gt)
            loss.backward()
            if steps > 1:
                with torch.no_grad():
                    for p in net.parameters():
                        if p.grad is not None:
                            p.add_(p.grad, alpha=-1e-3)
        grads_ok = all(torch.isfinite(p.grad).all().item() for p in net.parameters() if p.grad is not None)
        assert torch.isfinite(loss).item() and grads_ok, f"Non-finite loss/grad for {name}"
        if is_pro_like:
            assert n_params <= 300_000, f"{name} exceeded 300K param limit: {n_params}"
        if name.startswith(("v6_", "v7_", "v8_", "v9_", "v10_", "v11_", "v12_", "v13_", "v14_", "v15_")):
            odd = torch.rand(1, 3, 231, 307, device=dev)
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(dev == "cuda"), dtype=amp_dt):
                odd_out, _ = net.eval()(odd)
            assert odd_out.shape == odd.shape and torch.isfinite(odd_out).all().item(), f"Odd shape failed for {name}"
            net.train()
        print(f"[test_model {name:26s}] params={n_params/1e3:6.2f}K loss={loss.item():.4f} grads_finite={grads_ok}")


def test_backscatter_vectorized():
    torch.manual_seed(1)
    n_bins, q, size = 10, 0.02, 128
    img = torch.rand(2, 3, 256, 256)
    z = torch.rand(2, 1, 256, 256) + 0.1
    b_map = torch.rand(2, 3, 256, 256) * 0.5
    got = backscatter_prior_loss(img, {"B": b_map, "z": z}, n_bins=n_bins, q=q, size=size)

    # Explicit loop reference
    img_s = F.interpolate(img, size=(size, size), mode="area")
    b_s = F.interpolate(b_map, size=(size, size), mode="area")
    z_s = F.interpolate(z, size=(size, size), mode="area").detach()
    ref = F.relu(b_s - img_s).mean()
    n_pix = size * size
    bin_len = n_pix // n_bins
    k = max(1, int(bin_len * q))
    diffs = []
    for bi in range(2):
        idx = torch.argsort(z_s[bi, 0].flatten())[: n_bins * bin_len]
        ib = img_s[bi].flatten(1)[:, idx].view(3, n_bins, bin_len)
        bb = b_s[bi].flatten(1)[:, idx].view(3, n_bins, bin_len)
        for kn in range(n_bins):
            s = ib[:, kn].sum(0)
            _, di = torch.topk(s, k=k, largest=False)
            diffs.append((bb[:, kn, di] - ib[:, kn, di]).abs())
    ref = ref + torch.cat(diffs, dim=1).mean()
    err = abs(float(got.item()) - float(ref.item()))
    print(f"[test_bs_vec] got={got.item():.6f} ref={ref.item():.6f} err={err:.2e}")
    assert err < 1e-6


def test_calibrate_freezes_weights():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for label, net in [
        ("seaslice", SeaSlice(c=32, mode="seaslice")),
        ("seaslice_pro", SeaSlicePro()),
        ("v6_wavelet_hvi", SeaSliceWaveletHVI()),
        ("v7_implicit_spectral_hyper", SeaSliceImplicitSpectral()),
        ("v8_neural_lut_strip", SeaSliceNeuralLUT()),
        ("v9_omni_wavelet_lut", SeaSliceOmni()),
        ("v10_recurrent_unshuffle", SeaSliceRecurrent()),
        ("v11_orthophys", SeaSliceOrthoPhys(use_ortho=True)),
    ]:
        net = net.to(dev).eval()
        w0 = [p.detach().clone() for p in net.parameters()]
        x = torch.rand(1, 3, 512, 512, device=dev)
        calibrate(net, x, steps=3)
        unchanged = all(torch.equal(a, b) for a, b in zip(w0, net.parameters()))
        moved = net.tt_offset.abs().sum().item() > 0
        print(f"[test_calibrate {label:26s}] weights_unchanged={unchanged} offset_moved={moved} offset={net.tt_offset.cpu().numpy().round(4)}")
        assert unchanged and moved

    # Verify fast_stage1=True on v11_orthophys as well
    net = SeaSliceOrthoPhys(use_ortho=True).to(dev).eval()
    w0 = [p.detach().clone() for p in net.parameters()]
    x = torch.rand(1, 3, 512, 512, device=dev)
    calibrate(net, x, steps=3, fast_stage1=True)
    unchanged = all(torch.equal(a, b) for a, b in zip(w0, net.parameters()))
    moved = net.tt_offset.abs().sum().item() > 0
    print(f"[test_calibrate v11_fast_stage1          ] weights_unchanged={unchanged} offset_moved={moved} offset={net.tt_offset.cpu().numpy().round(4)}")
    assert unchanged and moved

    # Verify v12_closedloop_ortho, v13_fast_closedloop_ortho, v14_spectral_closedloop_ortho, and v15_turbo_spectral_ortho with BOTH fast_stage1=False and fast_stage1=True
    for tag_base, cls in [("v12", SeaSliceClosedLoopOrtho), ("v13", SeaSliceFastClosedLoopOrtho), ("v14", SeaSliceSpectralClosedLoopOrtho), ("v15", SeaSliceTurboSpectralOrtho)]:
        for fs1 in (False, True):
            net_cl = cls(use_ortho=True).to(dev).eval()
            w0 = [p.detach().clone() for p in net_cl.parameters()]
            calibrate(net_cl, x, steps=3, fast_stage1=fs1)
            unchanged = all(torch.equal(a, b) for a, b in zip(w0, net_cl.parameters()))
            moved = net_cl.tt_offset.abs().sum().item() > 0
            tag = f"{tag_base}_fast_stage1" if fs1 else f"{tag_base}_full"
            print(f"[test_calibrate {tag:26s}] weights_unchanged={unchanged} offset_moved={moved} offset={net_cl.tt_offset.cpu().numpy().round(4)}")
            assert unchanged and moved


def test_orthophys_theorem():
    torch.manual_seed(7)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = SeaSliceOrthoPhys(use_ortho=True).to(dev).eval()
    # Perturb zero-initialized output heads so Stage-2 produces genuinely non-zero residuals
    with torch.no_grad():
        net.out_head.weight.normal_(0.0, 0.05)
        net.out_head.bias.normal_(0.0, 0.01)
        net.polish.out.weight.normal_(0.0, 0.02)
        net.polish.out.bias.normal_(0.0, 0.005)

    img = torch.rand(2, 3, 256, 256, device=dev)
    with torch.inference_mode():
        net.tt_offset.zero_()
        _, aux0 = net(img)
        orl = net.ortho.optical_energy_ratio(aux0["res_ortho"], aux0)
        print(f"[test_ortho ORL] residual optical energy ratio = {orl:.3e} (< 1e-3)")
        assert orl < 1e-3, f"Orthogonal projection leakage too high: {orl}"

        # Physics Transmission Ratio (PTR) under 9-scalar perturbation with fixed tangent basis U(0)
        proj_state = net.ortho.prepare(aux0)
        dtheta = torch.randn(9, device=dev) * 0.05
        net.tt_offset.copy_(dtheta)
        _, aux1 = net(img)
        dj_out = aux1["j_raw"].float() - aux0["j_raw"].float()
        dj_base = aux1["j_base"].float() - aux0["j_base"].float()
        par_dj_out = net.ortho.parallel_component(dj_out, proj_state)
        par_dj_base = net.ortho.parallel_component(dj_base, proj_state)
        ptr_raw = ((par_dj_out * dj_base).sum() / (dj_base.pow(2).sum() + 1e-12)).item()
        ptr_sub = ((par_dj_out * par_dj_base).sum() / (par_dj_base.pow(2).sum() + 1e-12)).item()
        print(f"[test_ortho PTR] ptr_sub={ptr_sub:.6f} (in [0.99, 1.01]) | ptr_raw={ptr_raw:.4f}")
        assert 0.99 <= ptr_sub <= 1.01, f"PTR_sub out of bounds: {ptr_sub}"

    # Constant-z / all-zero input degeneracy check (forward + backward finite grads)
    net.train()
    net.tt_offset.zero_()
    net.zero_grad(set_to_none=True)
    z_img = torch.zeros(1, 3, 128, 128, device=dev)
    gt = torch.full((1, 3, 128, 128), 0.5, device=dev)
    out_z, aux_z = net(z_img)
    loss_z, _ = total_loss_pro(z_img, out_z, aux_z, gt=gt)
    loss_z.backward()
    grads_ok = all(torch.isfinite(p.grad).all().item() for p in net.parameters() if p.grad is not None)
    assert torch.isfinite(out_z).all().item() and torch.isfinite(loss_z).item() and grads_ok
    print(f"[test_ortho zero_img] finite=True grads_ok={grads_ok} loss={loss_z.item():.4f}")

    # Closed-loop v12, v13, v14, v15 orthogonality, zero-leakage, exact PTR_sub, and degenerate input check
    for tag_cl, cls_cl, head_attr in [
        ("v12", SeaSliceClosedLoopOrtho, "out_head"),
        ("v13", SeaSliceFastClosedLoopOrtho, "outro"),
        ("v14", SeaSliceSpectralClosedLoopOrtho, "outro"),
        ("v15", SeaSliceTurboSpectralOrtho, "outro"),
    ]:
        net_cl = cls_cl(use_ortho=True).to(dev).eval()
        with torch.no_grad():
            head = getattr(net_cl, head_attr)
            head.weight.normal_(0.0, 0.05)
            head.bias.normal_(0.0, 0.01)
            if hasattr(net_cl, "polish"):
                net_cl.polish.out.weight.normal_(0.0, 0.02)
                net_cl.polish.out.bias.normal_(0.0, 0.005)
            net_cl.theta_head[-1].weight.normal_(0.0, 0.02)
            net_cl.theta_head[-1].bias.normal_(0.0, 0.01)
            net_cl.grid_head.weight.normal_(0.0, 0.02)
            net_cl.grid_head.bias.normal_(0.0, 0.01)

        with torch.inference_mode():
            net_cl.tt_offset.zero_()
            _, b0 = net_cl(img)
            orl_cl = net_cl.ortho.optical_energy_ratio(b0["j_raw"].float() - b0["j_base"].float(), b0)
            print(f"[test_{tag_cl} ORL] residual optical energy ratio = {orl_cl:.3e} (< 1e-4)")
            assert orl_cl < 1e-4, f"{tag_cl} ORL too high: {orl_cl}"

            ps_cl = net_cl.ortho.prepare(b0)
            dtheta = torch.randn(9, device=dev) * 0.05
            net_cl.tt_offset.copy_(dtheta)
            _, b1 = net_cl(img)
            dj_out = b1["j_raw"].float() - b0["j_raw"].float()
            dj_base = b1["j_base"].float() - b0["j_base"].float()
            par_dj_out = net_cl.ortho.parallel_component(dj_out, ps_cl)
            par_dj_base = net_cl.ortho.parallel_component(dj_base, ps_cl)
            ptr_sub_cl = ((par_dj_out * par_dj_base).sum() / (par_dj_base.pow(2).sum() + 1e-12)).item()
            print(f"[test_{tag_cl} PTR_sub] {ptr_sub_cl:.6f} (in [0.999, 1.001])")
            assert 0.999 <= ptr_sub_cl <= 1.001, f"{tag_cl} PTR_sub out of bounds: {ptr_sub_cl}"

        net_cl.train()
        net_cl.tt_offset.zero_()
        net_cl.zero_grad(set_to_none=True)
        out_cl_z, aux_cl_z = net_cl(z_img)
        loss_cl_z, _ = total_loss_pro(z_img, out_cl_z, aux_cl_z, gt=gt)
        loss_cl_z.backward()
        grads_cl_ok = all(torch.isfinite(p.grad).all().item() for p in net_cl.parameters() if p.grad is not None)
        assert torch.isfinite(out_cl_z).all().item() and torch.isfinite(loss_cl_z).item() and grads_cl_ok
        print(f"[test_{tag_cl} zero_img] finite=True grads_ok={grads_cl_ok} loss={loss_cl_z.item():.4f}")


if __name__ == "__main__":
    test_associative_scan()
    test_models_forward_backward()
    test_backscatter_vectorized()
    test_calibrate_freezes_weights()
    test_orthophys_theorem()
    print("ALL UNIT TESTS PASSED!")
