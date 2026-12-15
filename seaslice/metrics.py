"""
Image quality metrics for UIE evaluation:
  - PSNR, SSIM (standard RGB [0, 1] via skimage.metrics)
  - UIQM (Panetta et al., IEEE JOE 2016)
  - UCIQE (Yang & Sowmya, IEEE TIP 2015)
  - Optional LPIPS (gracefully disabled if offline weights cannot load)
  - Pilot P2: SVD rank-1 energy ratio on predicted log_T
"""
import cv2
import numpy as np
import torch
from scipy import ndimage
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def tensor_to_uint8(t: torch.Tensor) -> np.ndarray:
    """(3, H, W) tensor in [0, 1] -> (H, W, 3) uint8 RGB."""
    arr = t.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    return np.round(arr * 255.0).astype(np.uint8)


def calc_psnr(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(gt_u8, pred_u8, data_range=255))


def calc_ssim(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    return float(structural_similarity(gt_u8, pred_u8, channel_axis=2, data_range=255))


def calc_mse_u8(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    diff = pred_u8.astype(np.float64) - gt_u8.astype(np.float64)
    return float(np.mean(diff * diff))


def calc_entropy(img_u8: np.ndarray) -> float:
    """Shannon entropy (bits) of grayscale uint8 image."""
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _eme(ch: np.ndarray, window: int = 8) -> float:
    h, w = ch.shape
    nh, nw = h // window, w // window
    if nh == 0 or nw == 0:
        return 0.0
    blocks = ch[: nh * window, : nw * window].reshape(nh, window, nw, window).transpose(0, 2, 1, 3)
    bmax = blocks.max(axis=(2, 3))
    bmin = blocks.min(axis=(2, 3))
    valid = (bmax > 0) & (bmin > 0)
    if not np.any(valid):
        return 0.0
    ratio = np.where(valid, bmax / np.maximum(bmin, 1e-6), 1.0)
    vals = np.where(valid, 2.0 * np.log(ratio), 0.0)
    return float(vals.sum() / (nh * nw))


def _plip_log_amee(img_f: np.ndarray, window: int = 10) -> float:
    """Logarithmic Michelson contrast measure (PLIP) used in Panetta UIQM UIConM."""
    h, w = img_f.shape[:2]
    nh, nw = h // window, w // window
    if nh == 0 or nw == 0:
        return 0.0
    if img_f.ndim == 3:
        blocks = img_f[: nh * window, : nw * window].reshape(nh, window, nw, window, img_f.shape[2]).transpose(0, 2, 1, 3, 4)
        axes = (2, 3, 4)
    else:
        blocks = img_f[: nh * window, : nw * window].reshape(nh, window, nw, window).transpose(0, 2, 1, 3)
        axes = (2, 3)
    bmax = blocks.max(axis=axes)
    bmin = blocks.min(axis=axes)
    denom = bmax + bmin
    num = bmax - bmin
    valid = (denom > 1e-6) & (num > 1e-6)
    c = np.where(valid, num / np.maximum(denom, 1e-6), 1e-6)
    vals = np.where(valid, -1.0 * np.power(c, 1.026) * np.log(c), 0.0)
    return float(vals.sum() / (nh * nw))


def calc_uiqm(img_u8: np.ndarray) -> float:
    """
    Faithful Panetta et al. (IEEE JOE 2016) / FUnIE-GAN UIQM:
      UIQM = 0.0282 * UICM + 0.2953 * UISM + 3.5753 * UIConM
    """
    x = img_u8.astype(np.float64)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]

    # 1. UICM (colorfulness)
    rg = r - g
    yb = 0.5 * (r + g) - b
    n = rg.size
    rg_s = np.sort(rg.ravel())
    yb_s = np.sort(yb.ravel())
    k = int(0.1 * n)
    rg_t = rg_s[k : n - k] if n > 2 * k else rg_s
    yb_t = yb_s[k : n - k] if n > 2 * k else yb_s
    mu_rg, var_rg = np.mean(rg_t), np.var(rg_t)
    mu_yb, var_yb = np.mean(yb_t), np.var(yb_t)
    uicm = -0.0268 * np.sqrt(mu_rg ** 2 + mu_yb ** 2) + 0.1586 * np.sqrt(var_rg + var_yb)

    # 2. UISM (sharpness via normalized Sobel * channel + EME, Panetta Eq. 11)
    uism = 0.0
    for ch, w in zip((r, g, b), (0.299, 0.587, 0.114)):
        gx = ndimage.sobel(ch, axis=1)
        gy = ndimage.sobel(ch, axis=0)
        mag = np.hypot(gx, gy)
        edge = mag * (255.0 / (mag.max() + 1e-8))
        uism += w * _eme(edge * ch, window=10)

    # 3. UIConM (RGB block PLIP contrast)
    uiconm = _plip_log_amee(x, window=10)

    return float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm)


def calc_uciqe(img_u8: np.ndarray) -> float:
    """
    Faithful Yang & Sowmya (IEEE TIP 2015) UCIQE in CIELAB:
      UCIQE = 0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s
    """
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB).astype(np.float64)
    l = lab[..., 0] * (100.0 / 255.0)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0

    chroma = np.hypot(a, b)
    sigma_c = float(np.std(chroma) / 100.0)

    l_sorted = np.sort(l.ravel())
    n = l_sorted.size
    k = max(1, int(0.01 * n))
    con_l = float((np.mean(l_sorted[-k:]) - np.mean(l_sorted[:k])) / 100.0)

    sat = np.clip(chroma / np.maximum(l, 1.0), 0.0, 1.0)
    mu_s = float(np.mean(sat))

    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s)


class LPIPSMetric:
    """Lazy LPIPS wrapper that skips gracefully if offline pretrained weights are unavailable."""

    def __init__(self, device: str = "cpu"):
        self.fn = None
        try:
            import lpips

            self.fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
            self.device = device
        except Exception:
            self.fn = None

    @torch.inference_mode()
    def __call__(self, pred: torch.Tensor, gt: torch.Tensor):
        if self.fn is None:
            return None
        p = pred.to(self.device) * 2.0 - 1.0
        g = gt.to(self.device) * 2.0 - 1.0
        return float(self.fn(p, g).mean().item())


class NIQEMetric:
    """Lazy pyiqa NIQE wrapper that gracefully disables itself if offline weights are unavailable."""

    def __init__(self, device: str = "cpu"):
        self.fn = None
        try:
            import pyiqa

            self.fn = pyiqa.create_metric("niqe", device=device)
            self.device = device
        except Exception:
            self.fn = None

    @torch.inference_mode()
    def __call__(self, pred: torch.Tensor):
        if self.fn is None:
            return None
        return float(self.fn(pred.to(self.device).clamp(0.0, 1.0)).mean().item())


def log_t_svd_energy(log_t: torch.Tensor):
    """
    Pilot P2: given log_t (B, 3, H, W), compute per-image singular values of (HW, 3)
    and return mean sigma_1 / sum(sigma_i) and sigma_1^2 / sum(sigma_i^2).
    """
    b = log_t.shape[0]
    ratios_l1, ratios_l2 = [], []
    for i in range(b):
        mat = log_t[i].float().permute(1, 2, 0).reshape(-1, 3)
        s = torch.linalg.svdvals(mat)
        ratios_l1.append(float((s[0] / (s.sum() + 1e-12)).item()))
        s2 = s.pow(2)
        ratios_l2.append(float((s2[0] / (s2.sum() + 1e-12)).item()))
    return ratios_l1, ratios_l2
