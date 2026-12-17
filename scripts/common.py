"""Shared model factory and helpers for training/evaluation scripts."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from baselines import ShallowUWnet, TinyUNet  # noqa: E402
from seaslice import (  # noqa: E402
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
    SeaSliceV16,
    SeaSliceWaveletHVI,
)


def build_model(
    model_name: str,
    c: int = 32,
    c_ref: int = 32,
    grid_size: int = 16,
    grid_depth: int = 8,
    scan_mode: str = "none",
    use_residual: bool = True,
    use_gain_gate: bool = True,
    drop_path: float = 0.0,
    n_steps: int = 1,
):
    if model_name.startswith("external_"):
        from baselines.pinned_uie import ExternalUIE
        return ExternalUIE(model_name[len("external_"):])
    if model_name == "seaslice_pro":
        return SeaSlicePro(
            c=c,
            c_ref=c_ref,
            grid_size=grid_size if grid_size != 16 else 32,
            grid_depth=grid_depth if grid_depth != 8 else 12,
            low_res=256,
            drop_path=drop_path,
            n_steps=n_steps,
        )
    if model_name == "v6_wavelet_hvi":
        return SeaSliceWaveletHVI(
            c=c,
            c_ref=c_ref if c_ref != 32 else 24,
            drop_path=drop_path,
        )
    if model_name == "v7_implicit_spectral_hyper":
        return SeaSliceImplicitSpectral(
            c=c,
            c_ref=c_ref if c_ref != 32 else 28,
            drop_path=drop_path,
        )
    if model_name == "v8_neural_lut_strip":
        return SeaSliceNeuralLUT(
            c=c,
            c_ref=c_ref if c_ref != 32 else 28,
            drop_path=drop_path,
        )
    if model_name == "v9_omni_wavelet_lut":
        return SeaSliceOmni(
            c=c,
            drop_path=drop_path,
        )
    if model_name == "v10_recurrent_unshuffle":
        return SeaSliceRecurrent(
            c=c,
            drop_path=drop_path,
            n_steps=n_steps if n_steps != 1 else 3,
        )
    if model_name == "v11_orthophys":
        return SeaSliceOrthoPhys(
            c=c,
            drop_path=drop_path,
            n_steps=n_steps if n_steps != 1 else 3,
            use_ortho=True,
            hp_raw=True,
        )
    if model_name == "v11_no_ortho":
        return SeaSliceOrthoPhys(
            c=c,
            drop_path=drop_path,
            n_steps=n_steps if n_steps != 1 else 3,
            use_ortho=False,
            hp_raw=True,
        )
    if model_name == "v12_closedloop_ortho":
        return SeaSliceClosedLoopOrtho(
            drop_path=drop_path,
            n_steps=n_steps if n_steps != 1 else 3,
            use_ortho=True,
        )
    if model_name == "v13_fast_closedloop_ortho":
        return SeaSliceFastClosedLoopOrtho(
            drop_path=drop_path,
            use_ortho=True,
        )
    if model_name == "v14_spectral_closedloop_ortho":
        return SeaSliceSpectralClosedLoopOrtho(
            drop_path=drop_path,
            use_ortho=True,
        )
    if model_name == "v15_turbo_spectral_ortho":
        return SeaSliceTurboSpectralOrtho(
            drop_path=drop_path,
            use_ortho=True,
        )
    if model_name in ("wwe_local", "wwe_width16"):
        from baselines.wwe_adapter import WWEControl
        return WWEControl(width=16 if model_name == "wwe_width16" else 32)
    if model_name in ("v16_p_no_feedback", "v16_e_no_feedback"):
        from seaslice.controls import NoFeedback
        return NoFeedback(model_name.split("_")[1].upper(), drop_path=drop_path)
    if model_name in ("v16_p_no_preview", "v16_e_no_preview"):
        from seaslice.controls import NoPreview
        return NoPreview(model_name.split("_")[1].upper(), drop_path=drop_path)
    if model_name in ("v16_p_generic", "v16_e_generic"):
        from seaslice.controls import LearnedPreview
        return LearnedPreview(model_name.split("_")[1].upper(), drop_path=drop_path)
    if model_name in ("v16_p_no_ortho", "v16_e_no_ortho"):
        return SeaSliceV16(model_name.split("_")[1].upper(), drop_path=drop_path, use_ortho=False)
    if model_name in ("v18_p", "v18_e"):
        from seaslice.v18 import SeaSliceV18
        return SeaSliceV18(model_name[-1].upper(), drop_path=drop_path)
    if model_name == "v17_e":
        return SeaSliceV16("E", drop_path=drop_path, gain_decoder=True)
    if model_name in ("v16_p", "v16_e"):
        return SeaSliceV16(model_name[-1].upper(), drop_path=drop_path)
    if model_name in ("seaslice", "simplified", "full_t", "affine"):
        return SeaSlice(
            c=c,
            grid_size=grid_size,
            grid_depth=grid_depth,
            low_res=256,
            mode=model_name,
            scan_mode=scan_mode,
            use_residual=use_residual,
            use_gain_gate=use_gain_gate,
        )
    if model_name == "tiny_unet":
        return TinyUNet(c=16)
    if model_name == "shallow_uwnet":
        return ShallowUWnet(ch=64)
    raise ValueError(f"Unknown model_name: {model_name}")
