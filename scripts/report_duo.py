"""Paired descriptive intervals for the locked DUO validation images."""
from pathlib import Path
import json
import numpy as np

ROOT = Path("outputs/duo_validation_v1")
KEYS = ("uiqm", "uciqe", "niqe", "uranker", "entropy", "high", "low")


def main():
    files = sorted(ROOT.glob("*.json"))
    data = {}
    manifest = json.loads(Path("refine-logs/duo_validation_v1.json").read_text())
    names = [r["file"] for r in manifest["images"]]
    for path in files:
        result = json.loads(path.read_text())
        if result["manifest"] != "43de6f51a9fd068cea6f1fa34a1fe31f763c69a8086a8a602d4b1ebcc6b4478a":
            raise ValueError(path)
        rows = result["images"]
        if len(rows) != 120 or [r["file"] for r in rows] != names:
            raise ValueError(path)
        a = np.array([[r[k] for k in KEYS] for r in rows])
        if not np.isfinite(a).all() or not np.allclose(a.mean(0), [result["mean"][k] for k in KEYS]):
            raise ValueError(path)
        data[result["model"]] = a
        print(result["model"], *np.round(a.mean(0), 6))
    idx = np.random.default_rng(42).integers(0, 120, size=(10000, 120))
    for model, ref in [("v16_p_seed42", "raw"), ("v16_e_seed42", "raw"),
                       ("v16_p_seed42", "v16_e_seed42")]:
        diff = data[model] - data[ref]
        ci = np.quantile(diff[idx].mean(1), [0.025, 0.975], axis=0)
        print(model, "minus", ref)
        for k, d, lo, hi in zip(KEYS, diff.mean(0), *ci):
            print(f"{k} {d:+.6f} [{lo:+.6f}, {hi:+.6f}]")


if __name__ == "__main__":
    main()
