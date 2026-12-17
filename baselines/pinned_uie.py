"""Adapters for shared-budget comparisons. Source archives stay outside Git."""
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType
from zipfile import ZipFile

from torch import nn

ROOT = Path(__file__).resolve().parents[1] / "outputs/external"
# repo folder, source, SHA-256 after CRLF normalization, constructor, RGB result index
SOURCES = {
    "sfg": ("SFGNet", "SFGnet.py", "352ce34e38b0ef8d9257dbe8051d1679ebf0f304ee9e5b98a6581bf0b47f425d", "SFGNet", 1),
    "aqua": ("AquaClarity", "models/Aqua.py", "5a5659aeff1864494872e78f1def2081a615df02299b52697a0ea60b40fa4543", "Model", None),
    "phaseformer": ("Phaseformer", "model_with_eca.py", "356660ba157814cdca8fd5ec6c8f30cb92b24d23c2b182f441d3916cf8864848", "Restormer", 0),
    "fdce": ("FDCE-Net", "fdce_net.py", "00ccefec1685aba56ae2c618a24c59deb2b3f5bcf1887dcec595b4573e33f38e", "fdce_net", 2),
    "cdf": ("CDF-UIE", "src/CDF_UIE_arch.py", "45690710ed1d728a79b8dde44419d4de7639a11a21147c9801db8e3d4a21d241", "InteractNet", 0),
}
COLOR_SHA = "6227de57ff341caca0b1f0a2bbac6c9de9c137a285a6bbafb04799b12049da64"


def checked_module(archive, file, digest):
    source = archive.read(file).replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if sha256(source).hexdigest() != digest:
        raise ValueError(f"Unexpected upstream source for {file}")
    if file == "SFGnet.py":
        # Follow the caller's device instead of hardcoding GPU 0 in the gradient operator.
        source = source.replace(b"requires_grad = False).cuda()", b"requires_grad = False)")
        source = source.replace(b"self.g(xo).cuda()", b"self.g(xo)")
    module = ModuleType("_uie_" + Path(file).stem)
    module.__file__ = file
    exec(compile(source, file, "exec"), module.__dict__)
    return module


def network(key):
    repo, file, digest, cls, _ = SOURCES[key]
    with ZipFile(ROOT / f"{repo}-src.zip") as archive:
        if key != "fdce":
            return getattr(checked_module(archive, file, digest), cls)()
        if "color_encoder" in sys.modules:
            raise RuntimeError("Conflicting color_encoder module")
        encoder = checked_module(archive, "color_encoder.py", COLOR_SHA)
        # Upstream f_net.color_decoder refers to an undefined MultiScaleColorEncoder.
        # The only implementation in color_encoder.py is MultiScaleColorDecoder.
        encoder.MultiScaleColorEncoder = encoder.MultiScaleColorDecoder
        sys.modules["color_encoder"] = encoder
        try:
            return getattr(checked_module(archive, file, digest), cls)()
        finally:
            del sys.modules["color_encoder"]


class ExternalUIE(nn.Module):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.net = network(key)

    def forward(self, img):
        signed = self.key == "phaseformer"
        result = self.net(2 * img - 1 if signed else img)
        idx = SOURCES[self.key][-1]
        raw = result if idx is None else result[idx]
        if signed:
            raw = (raw + 1) / 2
        if raw.shape != img.shape:
            raise ValueError(f"{self.key}: unexpected prediction shape {raw.shape}")
        aux = dict(j_raw=raw, w_rmse_override=0.55, w_ssim_override=0.38, w_vgg_override=0.012)
        return (raw if self.training else raw.clamp(0, 1)), aux
