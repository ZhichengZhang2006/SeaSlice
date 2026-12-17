"""Validation-only pilot. The shared local CUDA lock excludes other suites."""
from pathlib import Path
import math
import sys
from hashlib import sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_v17 import q, run, ROOT, PILOT

OUT = ROOT / "outputs/v18_suite"
MODELS = ("v16_p", "v16_e", "v18_p", "v18_e")


def weight(m, ds):
    root = OUT if m.startswith("v18") or ds == "ufo" else ROOT / "outputs/evidence_suite/seed42"
    return root / m / ds / "best_audit.pt"


def jobs():
    yield "all", "cpu", "preflight", ["scripts/check_v18.py"], OUT / "preflight_cpu.json"
    for ds in PILOT:
        for m in MODELS:
            ck = weight(m, ds)
            if OUT in ck.parents:
                args = ["scripts/train.py", "--model", m, "--dataset", ds, "--epochs", str(q.EPOCHS[ds]),
                        *q.TRAIN, "--audit_val", "--validation_only", "--out_dir", str(ck.parent.relative_to(ROOT))]
                yield m, ds, "train", args, ck.parent / "VALIDATED.json"
            yield m, ds, "paired", ["scripts/validate_paired.py", str(ck)], (
                ROOT / "outputs/paired_validation_v1" / f"{m}_seed42_{ds}.json")
            if ds == "uieb":
                yield m, ds, "duo", ["scripts/validate_nr.py", str(ck)], (
                    ROOT / "outputs/duo_validation_v1" / f"{m}_seed42.json")
                yield m, ds, "probe", ["scripts/probe_reliability.py", str(ck)], (
                    ROOT / "outputs/reliability_v1" / f"{m}.json")
    yield "all", "uieb", "analysis", ["scripts/run_v18.py", "--timing"], OUT / "latency.json"


def complete(task):
    m, ds, phase, args, target = task
    data = q.read(target)
    if not data:
        return False
    if phase == "preflight":
        return all(data.get(k, {}).get("finite") and data[k].get("monotone") for k in MODELS[2:])
    if phase == "analysis":
        return data.get("split") == "val" and all(
            set(data.get(label, {}).get("summary", {})) == set(MODELS) for label in ("256_fp32", "1080p_amp"))
    ck = weight(m, ds)
    if not ck.exists():
        return False
    if phase == "train":
        status = q.read(target.parent / "status.json")
        return (data.get("validation_only") and data["model"] == m and data["dataset"] == ds
                and data["seed"] == 42 and data["audit_epoch"] > 0
                and math.isfinite(data["audit_val_psnr"]) and status["epoch"] == q.EPOCHS[ds])
    if data["checkpoint"] != sha256(ck.read_bytes()).hexdigest():
        raise ValueError(f"Stale scores at {target}")
    if phase == "probe":
        names = [r["file"] for r in q.read(ROOT / "refine-logs/duo_validation_v1.json")["images"]]
        keys = {"transmission_proxy"}
        if m.startswith("v18"):
            keys.add("learned_reliability")
        return (data["model"] == m and data["files"] == names and set(data["summary"]) == keys
                and all(len(data["per_image"][k]) == 120 for k in keys))
    if phase == "paired":
        return (data["model"] == m and data["dataset"] == ds and data["seed"] == 42
                and len(data["images"]) == q.read(ck.parent / ("VALIDATED.json" if OUT in ck.parents else "DONE.json"))["retained_val"]
                and all(math.isfinite(data["mean"][k]) for k in ("psnr", "ssim", "mse")))
    return (data["model"] == m + "_seed42" and len(data["images"]) == 120
            and data["manifest"] == "43de6f51a9fd068cea6f1fa34a1fe31f763c69a8086a8a602d4b1ebcc6b4478a"
            and all(math.isfinite(data["mean"][k]) for k in ("niqe", "uiqm", "uciqe", "uranker")))


def pilot(state):
    tasks = list(jobs())
    for i, task in enumerate(tasks, 1):
        m, ds, phase, args, target = task
        if (OUT / "STOP_AFTER_JOB").exists():
            return "Paused by STOP_AFTER_JOB"
        q.update(state, step=i, model=m, dataset=ds, phase=phase, child=None, seed=42,
                 statusFile=str(target.parent / "status.json"), detail="Checking")
        if not complete(task):
            q.launch(task, state, validator=complete)
    from scripts.gate_v18 import report
    decisions = report(tasks, OUT, q)
    lines = ["# Validation only", "", "Visual review and borderline repeats remain pending.", ""]
    for v, decision in decisions.items():
        failed = [k for k, ok in decision["checks"].items() if not ok]
        lines.append(f"- {v.upper()} failed criteria {failed}")
    lines.extend(["", "| Model | Split | Means |", "|---|---|---|"])
    for m, ds, phase, _, target in tasks:
        if phase in ("paired", "duo"):
            lines.append(f"| {m} | {ds if phase == 'paired' else 'DUO'} | {q.read(target)['mean']} |")
    (OUT / "results.md").write_text("\n".join(lines), encoding="utf8")
    return "Validation complete. Review scores, timing and artifacts before expansion."


if __name__ == "__main__":
    if "--timing" in sys.argv:
        from scripts.benchmark_evidence import benchmark
        settings = [("256_fp32", 256, 256, False, 10, 32), ("1080p_amp", 1080, 1920, True, 3, 6)]
        benchmark({m: m for m in MODELS}, OUT / "latency.json", settings,
                  validation_weights={m: weight(m, "uieb") for m in MODELS})
    elif "--plan" in sys.argv:
        for t in jobs():
            print(*t[:3], "verified" if complete(t) else "pending")
    else:
        run(OUT, len(list(jobs())), pilot)
