"""Apply the registered numerical criteria. Never authorize expansion by score alone."""
from math import isclose, isfinite
from statistics import fmean, median

FR = ("psnr", "ssim", "mse")
NR = ("uiqm", "uciqe", "niqe", "uranker")
DOMAINS = ("uieb", "ufo", "euvp_s")


def differences(old, new, keys):
    def unpack(data):
        rows = data["images"]
        names = [r["file"] for r in rows]
        if not names or len(names) != len(set(names)):
            raise ValueError("Missing or repeated validation inputs")
        for k in keys:
            if not all(isfinite(r[k]) for r in rows) or not isclose(
                    fmean(r[k] for r in rows), data["mean"][k], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"Mean mismatch for {k}")
        return names

    if unpack(old) != unpack(new):
        raise ValueError("Mismatched paired inputs")
    if keys == NR and (len(old["images"]) != 120 or old["manifest"] != new["manifest"]
                       or old["uranker_sha"] != new["uranker_sha"]):
        raise ValueError("Inconsistent DUO protocol")
    return {k: new["mean"][k] - old["mean"][k] for k in keys}


def criteria(variant, per_domain, base_mse, nr, speedup):
    if set(per_domain) != set(DOMAINS) or set(nr) != set(NR) or variant not in ("p", "e"):
        raise ValueError("Incomplete comparison")
    avg = {k: fmean(row[k] for row in per_domain.values()) for k in FR}
    wins = sum(row["psnr"] > 0 for row in per_domain.values())
    quality = avg["psnr"] >= 0.05 - 1e-12 and wins >= 2
    efficiency = variant == "e" and avg["psnr"] >= -0.05 - 1e-12 and speedup >= 1.1 - 1e-12
    directed = [v if k != "niqe" else -v for k, v in nr.items()]
    improved = sum(x > 0 for x in directed)
    maintained = sum(x >= 0 for x in directed)
    checks = dict(psnr_or_efficiency=quality or efficiency, ssim=avg["ssim"] >= -0.0005 - 1e-12,
                  mse=avg["mse"] <= base_mse * 0.01 + 1e-12, nr=improved >= 2 and maintained >= 3)
    return dict(delta=avg, per_domain=per_domain, psnr_wins=wins, mse_ratio=1+avg["mse"]/base_mse,
                nr_delta=nr, nr_improved=improved, nr_not_worse=maintained, speedup=speedup,
                quality_path=quality, efficiency_path=efficiency, checks=checks)


def timing(block, model):
    rows = block["records"][model]
    if len(rows) != 8 or sorted(r["position"] for r in rows) != sorted(list(range(4))*2):
        raise ValueError("Unbalanced timing order")
    if not all(isfinite(r[k]) and r[k] > 0 for r in rows for k in ("ms", "peak_increment_mib")):
        raise ValueError("Invalid timing or memory")
    return dict(ms=median(r["ms"] for r in rows), fps=1000/fmean(r["ms"] for r in rows),
                mib=max(r["peak_increment_mib"] for r in rows))


def assess(variant, scores, perf, costs):
    old, new = "v16_" + variant, "v18_" + variant
    per_domain = {ds: differences(scores[old, ds], scores[new, ds], FR) for ds in DOMAINS}
    nr = differences(scores[old, "duo"], scores[new, "duo"], NR)
    if perf["split"] != "val" or perf["batch"] != 1 or len(set(perf["images"])) != 8:
        raise ValueError("Expected balanced batch-one validation benchmark")
    for model in (old, new):
        if not (perf["models"][model]["checkpoint"] == scores[model, "uieb"]["checkpoint"]
                == scores[model, "duo"]["checkpoint"]) or perf["models"][model]["params"] != costs[model]["params"]:
            raise ValueError("Inconsistent model across accuracy and efficiency evaluations")
    times = {label: {m: timing(perf[label], m) for m in (old, new)} for label in ("256_fp32", "1080p_amp")}
    hd = times["1080p_amp"]
    result = criteria(variant, per_domain, fmean(scores[old, ds]["mean"]["mse"] for ds in DOMAINS),
                      nr, hd[old]["ms"]/hd[new]["ms"])
    params, ops, ms, fps = (300000, 5, 140, 7.14) if variant == "p" else (200000, 2.5, 65, 15.38)
    result["timing"] = times
    result["checks"].update(params=costs[new]["params"] <= params, gflops=costs[new]["gflops_est"] <= ops,
                            latency=hd[new]["ms"] <= ms, throughput=hd[new]["fps"] >= fps,
                            memory=all(t[new]["mib"] <= t[old]["mib"] for t in times.values()))
    result["numeric_pass"] = all(result["checks"].values())
    result["visual_review"] = "pending"
    return result


def report(tasks, output, q):
    scores = {(m, "duo" if phase == "duo" else ds): q.read(target)
              for m, ds, phase, _, target in tasks if phase in ("paired", "duo")}
    perf = q.read(output / "latency.json")
    costs = q.read(output / "preflight_cpu.json")
    decisions = {v: assess(v, scores, perf, costs) for v in ("p", "e")}
    q.write(output / "gate.json", decisions)
    return decisions
