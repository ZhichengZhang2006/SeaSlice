"""
Physics-informed losses, VGG19 perceptual loss, and 9-scalar Test-Time Physics Calibration (TTA).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import fourier
import torchvision.models as tv_models


_GAUSS_CACHE = {}


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3, device="cpu", dtype=torch.float32):
    key = (window_size, sigma, channels, str(device), dtype)
    cached = _GAUSS_CACHE.get(key)
    if cached is not None:
        return cached
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    w = w2d.expand(channels, 1, window_size, window_size).contiguous()
    _GAUSS_CACHE[key] = w
    return w


def ssim_loss(pred: torch.Tensor, gt: torch.Tensor, window_size: int = 11, per_image: bool = False) -> torch.Tensor:
    """Differentiable 1 - SSIM loss computed in float32."""
    with torch.amp.autocast("cuda", enabled=False):
        x = pred.float().clamp(0.0, 1.0)
        y = gt.float().clamp(0.0, 1.0)
        c = x.shape[1]
        win = _gaussian_window(window_size, 1.5, c, x.device, x.dtype)
        pad = window_size // 2
        mu_x = F.conv2d(x, win, padding=pad, groups=c)
        mu_y = F.conv2d(y, win, padding=pad, groups=c)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x2 = F.conv2d(x * x, win, padding=pad, groups=c) - mu_x2
        sig_y2 = F.conv2d(y * y, win, padding=pad, groups=c) - mu_y2
        sig_xy = F.conv2d(x * y, win, padding=pad, groups=c) - mu_xy
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / (
            (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2) + 1e-8
        )
        if per_image:
            return 1.0 - ssim_map.mean(dim=(1, 2, 3))
        return 1.0 - ssim_map.mean()


def fft_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Lightweight L1 amplitude loss in 2D FFT domain."""
    with torch.amp.autocast("cuda", enabled=False):
        p = fourier.rfft2(pred.float().clamp(0.0, 1.0), norm="ortho")
        g = fourier.rfft2(gt.float().clamp(0.0, 1.0), norm="ortho")
        return F.l1_loss(p.abs(), g.abs())


def redegradation_loss(img: torch.Tensor, gt: torch.Tensor, aux: dict) -> torch.Tensor:
    """Re-render input from GT using predicted T and B: ||GT * T + B - I||_1."""
    if "T" not in aux or "B" not in aux:
        return img.new_zeros(())
    with torch.amp.autocast("cuda", enabled=False):
        redeg = gt.float() * aux["T"].float() + aux["B"].float()
        return F.l1_loss(redeg, img.float())


def rank1_residual_loss(aux: dict) -> torch.Tensor:
    """Sparsity penalty on residual delta to keep log T approximately rank-1."""
    if "delta" not in aux:
        return next(iter(aux.values())).new_zeros(())
    return aux["delta"].float().abs().mean()


def backscatter_prior_loss(img: torch.Tensor, aux: dict, n_bins: int = 10, q: float = 0.02, size: int = 128) -> torch.Tensor:
    """
    100% vectorized differentiable Sea-thru backscatter prior:
      - Enforces physical upper bound B <= I everywhere.
      - Sorts pixels by predicted range z (detached), splits into n_bins quantiles,
        and aligns B to the darkest q fraction of pixels in each range bin.
    """
    if "B" not in aux:
        return img.new_zeros(())
    with torch.amp.autocast("cuda", enabled=False):
        img_s = F.interpolate(img.float(), size=(size, size), mode="area")
        b_s = F.interpolate(aux["B"].float(), size=(size, size), mode="area")
        loss = F.relu(b_s - img_s).mean()

        if "z" in aux:
            z_s = F.interpolate(aux["z"].float(), size=(size, size), mode="area").detach()
        elif "log_t" in aux:
            z_s = (-F.interpolate(aux["log_t"].float().mean(1, keepdim=True), size=(size, size), mode="area")).detach()
        else:
            return loss

        bsz = img_s.shape[0]
        n_pix = size * size
        bin_len = n_pix // n_bins
        m_pix = bin_len * n_bins

        z_flat = z_s.view(bsz, n_pix)
        idx = torch.argsort(z_flat, dim=-1)[:, :m_pix]
        idx_c = idx[:, None, :].expand(-1, 3, -1)

        img_bins = torch.gather(img_s.view(bsz, 3, n_pix), 2, idx_c).view(bsz, 3, n_bins, bin_len)
        b_bins = torch.gather(b_s.view(bsz, 3, n_pix), 2, idx_c).view(bsz, 3, n_bins, bin_len)

        intensity = img_bins.sum(dim=1)  # (B, n_bins, bin_len)
        k = max(1, int(bin_len * q))
        _, dark_idx = torch.topk(intensity, k=k, dim=-1, largest=False)
        dark_idx_c = dark_idx[:, None, :, :].expand(-1, 3, -1, -1)

        img_dark = torch.gather(img_bins, 3, dark_idx_c)
        b_dark = torch.gather(b_bins, 3, dark_idx_c)
        return loss + F.l1_loss(b_dark, img_dark)


def gray_world_loss(j: torch.Tensor) -> torch.Tensor:
    mu = j.float().mean(dim=(2, 3))
    return ((mu - mu.mean(dim=1, keepdim=True)) ** 2).mean()


def charbonnier_loss(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.sqrt((pred.float() - gt.float()).pow(2) + eps).mean()


def rmse_loss(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-image RMSE loss targeting high-MSE outliers and maximizing PSNR."""
    return torch.sqrt((pred.float() - gt.float()).pow(2).mean(dim=(1, 2, 3)) + eps).mean()


class VGG19PerceptualLoss(nn.Module):
    """Frozen multi-scale VGG19 perceptual loss (relu1_2, relu2_2, relu3_4) using locally cached ImageNet weights."""

    def __init__(self, layers=(3, 8, 17), weights=(0.20, 0.35, 0.45), half_res: bool = False):
        super().__init__()
        self.half_res = half_res
        vgg = tv_models.vgg19(weights=tv_models.VGG19_Weights.IMAGENET1K_V1).features
        self.slices = nn.ModuleList()
        prev = 0
        for idx in layers:
            self.slices.append(nn.Sequential(*list(vgg.children())[prev : idx + 1]))
            prev = idx + 1
        self.slices.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.layer_weights = weights
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        p = pred.clamp(0.0, 1.0)
        g = gt.clamp(0.0, 1.0)
        if self.half_res and p.shape[-1] >= 128 and p.shape[-2] >= 128:
            p = F.avg_pool2d(p, 2)
            g = F.avg_pool2d(g, 2)
        x = (p - self.mean) / self.std
        y = (g - self.mean) / self.std
        loss = pred.new_zeros((), dtype=torch.float32)
        for sl, w in zip(self.slices, self.layer_weights):
            x = sl(x)
            with torch.no_grad():
                y = sl(y)
            loss = loss + w * F.l1_loss(x.float(), y.float())
        return loss


def total_loss_pro(img: torch.Tensor, pred: torch.Tensor, aux: dict, gt: torch.Tensor, vgg_fn=None, mixed: bool = False):
    """Loss for SeaSlice-Pro v4/v5: supports n_steps=1 (v4b) and n_steps>1 (v5 unrolled)."""
    j_steps = aux.get("j_steps")
    if j_steps is not None and len(j_steps) > 1:
        j_raw = j_steps[-1]
        l_charb = charbonnier_loss(j_raw, gt)
        l_rmse = rmse_loss(j_raw, gt)
        l_ssim = ssim_loss(j_raw, gt)
        l_fft = fft_loss(j_raw, gt)
        preserve_phys = bool(aux.get("preserve_phys_sup", False))
        if preserve_phys:
            loss = 0.85 * l_charb + 0.45 * l_rmse + 0.40 * l_ssim + 0.05 * l_fft
            stats = {"l1": float(l_charb.detach()), "rmse": float(l_rmse.detach()), "ssim": float(l_ssim.detach())}
            if vgg_fn is not None:
                l_vgg = vgg_fn(j_raw, gt)
                loss = loss + 0.02 * l_vgg
                stats["vgg"] = float(l_vgg.detach())
            for j_prev in j_steps[:-1]:
                loss = loss + 0.20 * (charbonnier_loss(j_prev, gt) + 0.25 * ssim_loss(j_prev, gt))
            if "j_phys" in aux:
                l_phys = charbonnier_loss(aux["j_phys"], gt)
                loss = loss + 0.30 * l_phys
                stats["phys"] = float(l_phys.detach())
            if "j_base" in aux:
                l_base = charbonnier_loss(aux["j_base"], gt)
                w_base = float(aux.get("w_base_override", 0.15))
                loss = loss + w_base * l_base
                stats["base"] = float(l_base.detach())
            if "reg_loss" in aux:
                loss = loss + aux["reg_loss"].float()
            if not mixed:
                if "T" in aux and "B" in aux:
                    l_rd = redegradation_loss(img, gt, aux)
                    l_bs = backscatter_prior_loss(img, aux)
                    loss = loss + 0.015 * l_rd + 0.003 * l_bs
                if "delta" in aux:
                    loss = loss + 0.005 * rank1_residual_loss(aux)
            stats["total"] = float(loss.detach())
            return loss, stats
        loss = 1.00 * l_charb + 0.35 * l_rmse + 0.45 * l_ssim + 0.05 * l_fft
        stats = {"l1": float(l_charb.detach()), "rmse": float(l_rmse.detach()), "ssim": float(l_ssim.detach())}
        if vgg_fn is not None:
            l_vgg = vgg_fn(j_raw, gt)
            loss = loss + 0.025 * l_vgg
            stats["vgg"] = float(l_vgg.detach())
        for j_prev in j_steps[:-1]:
            loss = loss + 0.25 * (charbonnier_loss(j_prev, gt) + 0.25 * ssim_loss(j_prev, gt))
        if "j_phys" in aux:
            l_phys = charbonnier_loss(aux["j_phys"], gt)
            loss = loss + 0.15 * l_phys
            stats["phys"] = float(l_phys.detach())
        if not mixed:
            if "T" in aux and "B" in aux:
                l_rd = redegradation_loss(img, gt, aux)
                l_bs = backscatter_prior_loss(img, aux)
                loss = loss + 0.01 * l_rd + 0.002 * l_bs
            if "delta" in aux:
                loss = loss + 0.005 * rank1_residual_loss(aux)
        stats["total"] = float(loss.detach())
        return loss, stats

    j_raw = aux.get("j_raw", pred)
    l_charb = charbonnier_loss(j_raw, gt)
    l_rmse = rmse_loss(j_raw, gt)
    l_ssim = ssim_loss(j_raw, gt)
    l_fft = fft_loss(j_raw, gt)
    w_rmse = float(aux.get("w_rmse_override", 0.45))
    w_ssim = float(aux.get("w_ssim_override", 0.35))
    loss = 0.85 * l_charb + w_rmse * l_rmse + w_ssim * l_ssim + 0.05 * l_fft

    stats = {"l1": float(l_charb.detach()), "rmse": float(l_rmse.detach()), "ssim": float(l_ssim.detach())}
    if vgg_fn is not None:
        l_vgg = vgg_fn(j_raw, gt)
        w_vgg = float(aux.get("w_vgg_override", 0.02))
        loss = loss + w_vgg * l_vgg
        stats["vgg"] = float(l_vgg.detach())
    if "j_phys" in aux:
        l_phys = charbonnier_loss(aux["j_phys"], gt)
        w_phys = float(aux.get("w_phys_override", 0.30))
        loss = loss + w_phys * l_phys
        stats["phys"] = float(l_phys.detach())
    if "j_base" in aux:
        l_base = charbonnier_loss(aux["j_base"], gt)
        w_base = float(aux.get("w_base_override", 0.15))
        loss = loss + w_base * l_base
        stats["base"] = float(l_base.detach())
    if "j_lut" in aux:
        l_lut = charbonnier_loss(aux["j_lut"], gt)
        loss = loss + 0.15 * l_lut
        stats["lut"] = float(l_lut.detach())
    if "reg_loss" in aux:
        loss = loss + aux["reg_loss"].float()
    if not mixed:
        if "T" in aux and "B" in aux:
            l_rd = redegradation_loss(img, gt, aux)
            l_bs = backscatter_prior_loss(img, aux)
            loss = loss + 0.015 * l_rd + 0.003 * l_bs
        if "delta" in aux:
            loss = loss + 0.005 * rank1_residual_loss(aux)

    stats["total"] = float(loss.detach())
    return loss, stats


def total_loss(img: torch.Tensor, pred: torch.Tensor, aux: dict, gt: torch.Tensor = None, weights: dict = None):
    w = weights or {
        "l1": 1.0,
        "ssim": 0.2,
        "fft": 0.05,
        "redeg": 0.25,
        "rank1": 0.05,
        "bs": 0.02,
        "gw": 0.05,
    }
    j_raw = aux.get("j_raw", pred)
    loss = img.new_zeros((), dtype=torch.float32)
    stats = {}

    if "delta" in aux and w.get("rank1", 0.0) > 0:
        l_r1 = rank1_residual_loss(aux)
        loss = loss + w["rank1"] * l_r1
        stats["rank1"] = float(l_r1.detach())

    if "B" in aux and w.get("bs", 0.0) > 0:
        l_bs = backscatter_prior_loss(img, aux)
        loss = loss + w["bs"] * l_bs
        stats["bs"] = float(l_bs.detach())

    if gt is not None:
        l_l1 = F.l1_loss(j_raw.float(), gt.float())
        l_ssim = ssim_loss(j_raw, gt)
        l_fft = fft_loss(j_raw, gt)
        loss = loss + w["l1"] * l_l1 + w["ssim"] * l_ssim + w["fft"] * l_fft
        stats["l1"] = float(l_l1.detach())
        stats["ssim"] = float(l_ssim.detach())
        stats["fft"] = float(l_fft.detach())
        if "T" in aux and w.get("redeg", 0.0) > 0:
            l_rd = redegradation_loss(img, gt, aux)
            loss = loss + w["redeg"] * l_rd
            stats["redeg"] = float(l_rd.detach())
    else:
        l_gw = gray_world_loss(j_raw.clamp(0.0, 1.0))
        loss = loss + w.get("gw", 0.05) * l_gw
        stats["gw"] = float(l_gw.detach())

    stats["total"] = float(loss.detach())
    return loss, stats


def calibrate(
    net,
    img: torch.Tensor,
    steps: int = 3,
    lr: float = 0.03,
    size: int = 256,
    w_anchor: float = 0.5,
    w_bs: float = 1.0,
    w_clip: float = 0.5,
    w_gw: float = 0.05,
    fast_stage1: bool = False,
):
    """
    Test-time physics calibration: freeze ALL network weights, adapt ONLY the 9 global
    scalar offsets (beta_D, beta_B, B_inf) at low resolution using reference-free physical losses.
    When fast_stage1=True (valid for OrthoPhys models), calibrates directly on Stage-1 physics().
    """
    was_training = net.training
    net.eval()
    x = F.interpolate(img, size=(size, size), mode="area")
    flags = [p.requires_grad for p in net.parameters()]
    for p in net.parameters():
        p.requires_grad_(False)

    offset = torch.zeros(9, device=img.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([offset], lr=lr)
    tta_state = net.prepare_fast_tta(x) if (fast_stage1 and hasattr(net, "prepare_fast_tta")) else None
    use_s1 = bool(fast_stage1 and tta_state is None and hasattr(net, "physics"))
    for _ in range(steps):
        net.tt_offset = offset
        if tta_state is not None:
            j_base, aux = net.invert_fast_tta(x, tta_state, offset)
            j_raw = j_base.float()
        elif use_s1:
            j_base, _, _, _, aux = net.physics(x, offset)
            j_raw = j_base.float()
        else:
            j, aux = net(x)
            j_raw = aux.get("j_raw", j).float()
        l_bs = backscatter_prior_loss(x, aux)
        l_clip = F.relu(-j_raw).mean() + F.relu(j_raw - 1.0).mean()
        l_gw = gray_world_loss(j_raw.clamp(0.0, 1.0))
        l_anchor = offset.pow(2).mean()
        loss = w_bs * l_bs + w_clip * l_clip + w_gw * l_gw + w_anchor * l_anchor
        opt.zero_grad()
        loss.backward()
        opt.step()

    net.tt_offset = offset.detach()
    for p, f in zip(net.parameters(), flags):
        p.requires_grad_(f)
    if was_training:
        net.train()
    return net
