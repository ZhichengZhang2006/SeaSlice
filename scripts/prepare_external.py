"""Obtain the locked public architecture files without importing upstream training code."""
from pathlib import Path
import json
import subprocess
from zipfile import ZipFile
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.pinned_uie import ROOT, SOURCES, COLOR_SHA
from hashlib import sha256


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    pins = json.loads((ROOT.parents[1] / "baselines/sources.json").read_text())
    for key, (name, file, digest, _, _) in SOURCES.items():
        repo, = (r for r in pins if r.endswith("/" + name))
        commit = pins[repo]
        db = ROOT / (name + ".git")
        if not db.exists():
            subprocess.run(["git", "init", "--bare", db], check=True)
        base = ["git", "-C", db]
        if subprocess.run(base + ["cat-file", "-e", commit + "^{commit}"], capture_output=True).returncode:
            url = f"https://github.com/{repo}.git"
            if "locked-source" not in subprocess.check_output(base + ["remote"], text=True).splitlines():
                subprocess.run(base + ["remote", "add", "locked-source", url], check=True)
            if subprocess.check_output(base + ["remote", "get-url", "locked-source"], text=True).strip() != url:
                raise ValueError("Unexpected source remote")
            subprocess.run(base + ["fetch", "--depth=1", "--filter=blob:none", "--no-tags",
                                   "locked-source", commit], check=True)
        target = ROOT / (name + "-src.zip")
        files = {file: digest}
        if key == "fdce":
            files["color_encoder.py"] = COLOR_SHA
        if not target.exists():
            tmp = target.with_suffix(".pending")
            with ZipFile(tmp, "w") as z:
                for path in files:
                    z.writestr(path, subprocess.check_output(base + ["show", commit + ":" + path]))
        else:
            tmp = target
        with ZipFile(tmp) as z:
            for path, wanted in files.items():
                clean = lambda b: b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                original = subprocess.check_output(base + ["show", commit + ":" + path])
                if clean(z.read(path)) != clean(original) or sha256(clean(original)).hexdigest() != wanted:
                    raise ValueError(f"Unexpected upstream bytes at {repo}/{path}")
        if tmp != target:
            tmp.rename(target)
        print(key, commit, "verified")


if __name__ == "__main__":
    prepare()
