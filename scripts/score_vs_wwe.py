"""
Score SeaSlice versions strictly against WWE-UIE (WACV-2026) across the 30 benchmark
metrics (5 paired datasets + 2 unpaired datasets + 3 efficiency metrics), plus published baselines.
"""
import argparse
import json
import os


# Canonical metrics extracted verbatim from media_1796177192034_29d9a40c.xlsx (Sheets 1, 2, 4).
# Higher is better unless metric is in LOWER_BETTER.
LOWER_BETTER = {"MSE", "NIQE", "Params", "FLOPs(G=2xMACs)", "Runtime(s/img@256fp32)"}

WWE_TARGET = {
    ("UIEB", "SSIM"): 0.9159,
    ("UIEB", "PSNR"): 24.3306,
    ("UIEB", "MSE"): 431.041656,
    ("LSUI", "SSIM"): 0.9287,
    ("LSUI", "PSNR"): 30.7335,
    ("LSUI", "MSE"): 108.66,
    ("UFO", "SSIM"): 0.8646,
    ("UFO", "PSNR"): 28.3005,
    ("UFO", "MSE"): 115.043864,
    ("EUVP_S", "SSIM"): 0.8455,
    ("EUVP_S", "PSNR"): 27.4393,
    ("EUVP_S", "MSE"): 145.39512,
    ("EUVP_S", "UIQM"): 3.2708,
    ("EUVP_S", "UCIQE"): 0.3895,
    ("EUVP_D", "SSIM"): 0.9117,
    ("EUVP_D", "PSNR"): 22.4881,
    ("EUVP_D", "MSE"): 568.251565,
    ("EUVP_D", "UIQM"): 3.3239,
    ("EUVP_D", "UCIQE"): 0.3370,
    ("CH60", "UCIQE"): 0.3278,
    ("CH60", "NIQE"): 5.0298,
    ("CH60", "Entropy"): 7.2933,
    ("CH60", "UIQM"): 3.5334,
    ("U45", "UCIQE"): 0.3424,
    ("U45", "NIQE"): 4.3083,
    ("U45", "Entropy"): 7.4331,
    ("U45", "UIQM"): 3.4547,
    ("EFF", "Params"): 734051,
    ("EFF", "FLOPs(G=2xMACs)"): 6.250692608,
    ("EFF", "Runtime(s/img@256fp32)"): 0.017582957,
}

PUBLISHED_BASELINES = {
    "WWE-UIE(WACV-2026)": WWE_TARGET,
    "Phaseformer(WACV-2025)": {
        ("UIEB", "SSIM"): 0.9133, ("UIEB", "PSNR"): 24.085, ("UIEB", "MSE"): 456.6,
        ("LSUI", "SSIM"): 0.9055, ("LSUI", "PSNR"): 29.2322, ("LSUI", "MSE"): 118.759,
        ("UFO", "SSIM"): 0.8635, ("UFO", "PSNR"): 27.9119, ("UFO", "MSE"): 138.075,
        ("EUVP_S", "SSIM"): 0.8336, ("EUVP_S", "PSNR"): 27.0297, ("EUVP_S", "UIQM"): 3.4707, ("EUVP_S", "UCIQE"): 0.4252,
        ("EUVP_D", "SSIM"): 0.9025, ("EUVP_D", "PSNR"): 22.1492, ("EUVP_D", "UIQM"): 3.5567, ("EUVP_D", "UCIQE"): 0.4017,
        ("CH60", "UCIQE"): 0.38242, ("CH60", "NIQE"): 5.742169, ("CH60", "Entropy"): 7.292724, ("CH60", "UIQM"): 2.628398,
        ("U45", "UCIQE"): 0.380623, ("U45", "NIQE"): 4.207488, ("U45", "Entropy"): 7.444003, ("U45", "UIQM"): 2.628398,
        ("EFF", "Params"): 1779113, ("EFF", "FLOPs(G=2xMACs)"): 13.040681408, ("EFF", "Runtime(s/img@256fp32)"): 1.210390812,
    },
    "CDF-UIE(TGRS-2025)": {
        ("UIEB", "SSIM"): 0.817281, ("UIEB", "PSNR"): 20.194892, ("UIEB", "MSE"): 1122.43,
        ("LSUI", "SSIM"): 0.846999, ("LSUI", "PSNR"): 22.689833, ("LSUI", "MSE"): 549.650432,
        ("UFO", "SSIM"): 0.725072, ("UFO", "PSNR"): 23.053718, ("UFO", "MSE"): 365.953024,
        ("EUVP_S", "SSIM"): 0.8873, ("EUVP_S", "PSNR"): 28.6237, ("EUVP_S", "MSE"): 105.415, ("EUVP_S", "UIQM"): 2.7395, ("EUVP_S", "UCIQE"): 0.3877,
        ("EUVP_D", "SSIM"): 0.8943, ("EUVP_D", "PSNR"): 21.9788, ("EUVP_D", "MSE"): 579.221, ("EUVP_D", "UIQM"): 2.8883, ("EUVP_D", "UCIQE"): 0.3587,
        ("CH60", "UCIQE"): 0.501892, ("CH60", "NIQE"): 6.071212, ("CH60", "Entropy"): 7.06783, ("CH60", "UIQM"): 3.01311,
        ("U45", "UCIQE"): 0.390272, ("U45", "NIQE"): 4.596929, ("U45", "Entropy"): 7.334572, ("U45", "UIQM"): 3.446189,
        ("EFF", "Params"): 15901526, ("EFF", "FLOPs(G=2xMACs)"): 57.45659904, ("EFF", "Runtime(s/img@256fp32)"): 0.038719066,
    },
    "SS-UIE(AAAI-2025)": {
        ("UIEB", "SSIM"): 0.860309, ("UIEB", "PSNR"): 21.330721, ("UIEB", "MSE"): 697.263075,
        ("LSUI", "SSIM"): 0.907197, ("LSUI", "PSNR"): 27.16126, ("LSUI", "MSE"): 189.938025,
        ("UFO", "SSIM"): 0.808571, ("UFO", "PSNR"): 25.339024, ("UFO", "MSE"): 234.415125,
        ("EUVP_S", "SSIM"): 0.76222, ("EUVP_S", "PSNR"): 23.348071, ("EUVP_S", "MSE"): 337.969152, ("EUVP_S", "UIQM"): 3.110226, ("EUVP_S", "UCIQE"): 0.469637,
        ("EUVP_D", "SSIM"): 0.84155, ("EUVP_D", "PSNR"): 21.470608, ("EUVP_D", "MSE"): 628.883456, ("EUVP_D", "UIQM"): 3.335136, ("EUVP_D", "UCIQE"): 0.347061,
        ("CH60", "UCIQE"): 0.369044, ("CH60", "NIQE"): 6.2518, ("CH60", "Entropy"): 7.229112, ("CH60", "UIQM"): 2.258189,
        ("U45", "UCIQE"): 0.38539, ("U45", "NIQE"): 4.4273, ("U45", "Entropy"): 7.323116, ("U45", "UIQM"): 2.589618,
        ("EFF", "Params"): 2643977, ("EFF", "FLOPs(G=2xMACs)"): 12.443189248, ("EFF", "Runtime(s/img@256fp32)"): 0.088836843,
    },
    "AquaClarity(TCE-2026)": {
        ("UIEB", "SSIM"): 0.912, ("UIEB", "PSNR"): 23.3939, ("UIEB", "MSE"): 457.776,
        ("LSUI", "SSIM"): 0.9405, ("LSUI", "PSNR"): 30.1496, ("LSUI", "MSE"): 102.934575,
        ("UFO", "SSIM"): 0.866, ("UFO", "PSNR"): 27.6985, ("UFO", "MSE"): 140.9742,
        ("EUVP_S", "SSIM"): 0.889942, ("EUVP_S", "PSNR"): 27.957976, ("EUVP_S", "MSE"): 124.0677, ("EUVP_S", "UIQM"): 2.660645, ("EUVP_S", "UCIQE"): 0.27252,
        ("EUVP_D", "SSIM"): 0.899226, ("EUVP_D", "PSNR"): 22.031753, ("EUVP_D", "MSE"): 605.577825, ("EUVP_D", "UIQM"): 2.784543, ("EUVP_D", "UCIQE"): 0.263662,
        ("CH60", "UCIQE"): 0.3681, ("CH60", "NIQE"): 6.5793, ("CH60", "Entropy"): 7.39, ("CH60", "UIQM"): 3.4576,
        ("U45", "UCIQE"): 0.3732, ("U45", "NIQE"): 4.2946, ("U45", "Entropy"): 7.4156, ("U45", "UIQM"): 3.4553,
        ("EFF", "Params"): 40378267, ("EFF", "FLOPs(G=2xMACs)"): 71.70845056, ("EFF", "Runtime(s/img@256fp32)"): 0.533677131,
    },
    "CCL-Net(TMM-2025)": {
        ("UIEB", "SSIM"): 0.866301, ("UIEB", "PSNR"): 21.1274, ("UIEB", "MSE"): 690.081,
        ("LSUI", "SSIM"): 0.874615, ("LSUI", "PSNR"): 25.6013, ("LSUI", "MSE"): 250.8015,
        ("UFO", "SSIM"): 0.7951, ("UFO", "PSNR"): 24.3623, ("UFO", "MSE"): 278.232,
        ("EUVP_S", "SSIM"): 0.9157, ("EUVP_S", "PSNR"): 30.0251, ("EUVP_S", "MSE"): 79.72065, ("EUVP_S", "UIQM"): 3.5764, ("EUVP_S", "UCIQE"): 0.3693,
        ("EUVP_D", "SSIM"): 0.9168, ("EUVP_D", "PSNR"): 22.8616, ("EUVP_D", "MSE"): 497.96145, ("EUVP_D", "UIQM"): 3.4114, ("EUVP_D", "UCIQE"): 0.3243,
        ("CH60", "UCIQE"): 0.3537, ("CH60", "NIQE"): 5.6975, ("CH60", "Entropy"): 7.2908, ("CH60", "UIQM"): 2.0528,
        ("U45", "UCIQE"): 0.3591, ("U45", "NIQE"): 4.5442, ("U45", "Entropy"): 7.3719, ("U45", "UIQM"): 1.6712,
        ("EFF", "Params"): 451507, ("EFF", "FLOPs(G=2xMACs)"): 107.1697312, ("EFF", "Runtime(s/img@256fp32)"): 0.042066878,
    },
    "FDCE-Net(TCVST-2025)": {
        ("UIEB", "SSIM"): 0.900528, ("UIEB", "PSNR"): 22.688131, ("UIEB", "MSE"): 568.28952,
        ("LSUI", "SSIM"): 0.918709, ("LSUI", "PSNR"): 26.177544, ("LSUI", "MSE"): 218.5959,
        ("UFO", "SSIM"): 0.82717, ("UFO", "PSNR"): 24.002, ("UFO", "MSE"): 318.9578,
        ("EUVP_S", "SSIM"): 0.833828, ("EUVP_S", "PSNR"): 24.9187, ("EUVP_S", "MSE"): 240.5662, ("EUVP_S", "UIQM"): 1.823026,
        ("EUVP_D", "SSIM"): 0.897491, ("EUVP_D", "PSNR"): 21.7573, ("EUVP_D", "MSE"): 626.0012, ("EUVP_D", "UIQM"): 1.694986,
        ("CH60", "UCIQE"): 0.296195, ("CH60", "NIQE"): 7.299627, ("CH60", "Entropy"): 7.124192, ("CH60", "UIQM"): 3.603594,
        ("U45", "UCIQE"): 0.306809, ("U45", "NIQE"): 4.311607, ("U45", "Entropy"): 7.327762, ("U45", "UIQM"): 3.599741,
        ("EFF", "Params"): 16865734, ("EFF", "FLOPs(G=2xMACs)"): 46.880310589, ("EFF", "Runtime(s/img@256fp32)"): 0.26377289,
    },
    "WaterNet(TIP-2020)": {
        ("UIEB", "SSIM"): 0.8902, ("UIEB", "PSNR"): 23.2669414, ("UIEB", "MSE"): 671.01486,
        ("LSUI", "SSIM"): 0.8931, ("LSUI", "PSNR"): 24.3388, ("LSUI", "MSE"): 355.292,
        ("UFO", "SSIM"): 0.781, ("UFO", "PSNR"): 24.6429, ("UFO", "MSE"): 261.8554,
        ("EUVP_S", "SSIM"): 0.830356, ("EUVP_S", "PSNR"): 24.814, ("EUVP_S", "MSE"): 256.457441, ("EUVP_S", "UIQM"): 3.702539, ("EUVP_S", "UCIQE"): 0.335687,
        ("EUVP_D", "SSIM"): 0.913074, ("EUVP_D", "PSNR"): 22.543, ("EUVP_D", "MSE"): 554.06166, ("EUVP_D", "UIQM"): 3.613147, ("EUVP_D", "UCIQE"): 0.300836,
        ("CH60", "UCIQE"): 0.3807, ("CH60", "NIQE"): 6.6411, ("CH60", "Entropy"): 7.2373, ("CH60", "UIQM"): 4.1013,
        ("U45", "UCIQE"): 0.3794, ("U45", "NIQE"): 4.7478, ("U45", "Entropy"): 7.3669, ("U45", "UIQM"): 3.5468,
        ("EFF", "Params"): 1090668, ("EFF", "FLOPs(G=2xMACs)"): 71.422705664, ("EFF", "Runtime(s/img@256fp32)"): 0.033788804,
    },
    "SFG-Net(ICASSP-2024)": {
        ("UIEB", "SSIM"): 0.647576, ("UIEB", "PSNR"): 18.323525, ("UIEB", "MSE"): 1373.710403,
        ("LSUI", "SSIM"): 0.809871, ("LSUI", "PSNR"): 23.593224, ("LSUI", "MSE"): 413.222525,
        ("UFO", "SSIM"): 0.842405, ("UFO", "PSNR"): 25.947737, ("UFO", "MSE"): 205.187893,
        ("EUVP_S", "SSIM"): 0.87334, ("EUVP_S", "PSNR"): 26.6357, ("EUVP_S", "MSE"): 160.937, ("EUVP_S", "UIQM"): 3.1329,
        ("EUVP_D", "SSIM"): 0.8958, ("EUVP_D", "PSNR"): 21.8709,
        ("CH60", "UCIQE"): 0.32596, ("CH60", "NIQE"): 6.6736, ("CH60", "Entropy"): 7.045478, ("CH60", "UIQM"): 2.004258,
        ("U45", "UCIQE"): 0.355771, ("U45", "NIQE"): 4.336, ("U45", "Entropy"): 7.290223, ("U45", "UIQM"): 3.003643,
        ("EFF", "Params"): 1297701, ("EFF", "FLOPs(G=2xMACs)"): 81.574887424, ("EFF", "Runtime(s/img@256fp32)"): 0.035126979,
    },
}


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_speed_entry(speed_path, speed_name):
    rows = _load_json(speed_path)
    for row in rows:
        if row["name"] == speed_name:
            return row
    raise KeyError(f"Missing {speed_name} in {speed_path}")


def _extract_standard_metrics(uieb_j, lsui_j, ufo_j, euvp_s_j, euvp_d_j, speed_row):
    p_uieb = uieb_j["paired"]["uieb"]
    u_ch60 = uieb_j["unpaired"]["ch60"]
    u_u45 = uieb_j["unpaired"]["u45"]
    p_lsui = lsui_j["paired"]["lsui"]
    p_ufo = ufo_j["paired"]["ufo"]
    p_es = euvp_s_j["paired"]["euvp_s"]
    p_ed = euvp_d_j["paired"]["euvp_d"]
    fp32_256 = speed_row["resolutions"]["fp32"]["256x256"]
    return {
        ("UIEB", "SSIM"): p_uieb["ssim"],
        ("UIEB", "PSNR"): p_uieb["psnr"],
        ("UIEB", "MSE"): p_uieb["mse"],
        ("LSUI", "SSIM"): p_lsui["ssim"],
        ("LSUI", "PSNR"): p_lsui["psnr"],
        ("LSUI", "MSE"): p_lsui["mse"],
        ("UFO", "SSIM"): p_ufo["ssim"],
        ("UFO", "PSNR"): p_ufo["psnr"],
        ("UFO", "MSE"): p_ufo["mse"],
        ("EUVP_S", "SSIM"): p_es["ssim"],
        ("EUVP_S", "PSNR"): p_es["psnr"],
        ("EUVP_S", "MSE"): p_es["mse"],
        ("EUVP_S", "UIQM"): p_es["uiqm"],
        ("EUVP_S", "UCIQE"): p_es["uciqe"],
        ("EUVP_D", "SSIM"): p_ed["ssim"],
        ("EUVP_D", "PSNR"): p_ed["psnr"],
        ("EUVP_D", "MSE"): p_ed["mse"],
        ("EUVP_D", "UIQM"): p_ed["uiqm"],
        ("EUVP_D", "UCIQE"): p_ed["uciqe"],
        ("CH60", "UCIQE"): u_ch60["uciqe"],
        ("CH60", "NIQE"): u_ch60["niqe"],
        ("CH60", "Entropy"): u_ch60["entropy"],
        ("CH60", "UIQM"): u_ch60["uiqm"],
        ("U45", "UCIQE"): u_u45["uciqe"],
        ("U45", "NIQE"): u_u45["niqe"],
        ("U45", "Entropy"): u_u45["entropy"],
        ("U45", "UIQM"): u_u45["uiqm"],
        ("EFF", "Params"): int(speed_row["params"]),
        ("EFF", "FLOPs(G=2xMACs)"): round(float(speed_row["macs_256_G"]) * 2.0, 4),
        ("EFF", "Runtime(s/img@256fp32)"): round(float(fp32_256["ms"]) / 1000.0, 6),
    }


def _extract_v4b_metrics(eval_256_path, speed_row):
    ev = _load_json(eval_256_path)
    p = ev["paired"]
    u = ev["unpaired"]["uieb_best_ssim"]
    fp32_256 = speed_row["resolutions"]["fp32"]["256x256"]
    return {
        ("UIEB", "SSIM"): p["uieb_best_ssim"]["ssim"],
        ("UIEB", "PSNR"): p["uieb_best_ssim"]["psnr"],
        ("UIEB", "MSE"): p["uieb_best_ssim"]["mse"],
        ("LSUI", "SSIM"): p["lsui_cont_best"]["ssim"],
        ("LSUI", "PSNR"): p["lsui_cont_best"]["psnr"],
        ("LSUI", "MSE"): p["lsui_cont_best"]["mse"],
        ("UFO", "SSIM"): p["ufo_best"]["ssim"],
        ("UFO", "PSNR"): p["ufo_best"]["psnr"],
        ("UFO", "MSE"): p["ufo_best"]["mse"],
        ("EUVP_S", "SSIM"): p["euvp_s_best"]["ssim"],
        ("EUVP_S", "PSNR"): p["euvp_s_best"]["psnr"],
        ("EUVP_S", "MSE"): p["euvp_s_best"]["mse"],
        ("EUVP_S", "UIQM"): p["euvp_s_best"]["uiqm"],
        ("EUVP_S", "UCIQE"): p["euvp_s_best"]["uciqe"],
        ("EUVP_D", "SSIM"): p["euvp_d_cont_best"]["ssim"],
        ("EUVP_D", "PSNR"): p["euvp_d_cont_best"]["psnr"],
        ("EUVP_D", "MSE"): p["euvp_d_cont_best"]["mse"],
        ("EUVP_D", "UIQM"): p["euvp_d_cont_best"]["uiqm"],
        ("EUVP_D", "UCIQE"): p["euvp_d_cont_best"]["uciqe"],
        ("CH60", "UCIQE"): u["ch60"]["uciqe"],
        ("CH60", "NIQE"): u["ch60"]["niqe"],
        ("CH60", "Entropy"): u["ch60"]["entropy"],
        ("CH60", "UIQM"): u["ch60"]["uiqm"],
        ("U45", "UCIQE"): u["u45"]["uciqe"],
        ("U45", "NIQE"): u["u45"]["niqe"],
        ("U45", "Entropy"): u["u45"]["entropy"],
        ("U45", "UIQM"): u["u45"]["uiqm"],
        ("EFF", "Params"): int(speed_row["params"]),
        ("EFF", "FLOPs(G=2xMACs)"): round(float(speed_row["macs_256_G"]) * 2.0, 4),
        ("EFF", "Runtime(s/img@256fp32)"): round(float(fp32_256["ms"]) / 1000.0, 6),
    }


def score_against(ours, ref_dict):
    wins, ties, total = 0, 0, 0
    wins_ex, ties_ex, total_ex = 0, 0, 0
    checks = []
    for k, target in WWE_TARGET.items():
        if k not in ref_dict or ref_dict[k] is None:
            continue
        val = ours[k]
        ref = ref_dict[k]
        higher = k[1] not in LOWER_BETTER
        if abs(val - ref) < 1e-12:
            status = "TIE"
            ties += 1
        elif (val > ref) if higher else (val < ref):
            status = "WIN"
            wins += 1
        else:
            status = "LOSS"
        total += 1
        if k[1] != "UIQM":
            total_ex += 1
            if status == "WIN":
                wins_ex += 1
            elif status == "TIE":
                ties_ex += 1
        checks.append([k[0], k[1], val, ref, higher, status])
    return {
        "wins": wins,
        "ties": ties,
        "total": total,
        "win_rate": round(wins / max(1, total), 4),
        "wins_ex_uiqm": wins_ex,
        "total_ex_uiqm": total_ex,
        "win_rate_ex_uiqm": round(wins_ex / max(1, total_ex), 4),
        "checks": checks,
    }


def build_scorecard(model_label, ckpt_policy, ours, out_path):
    wwe_res = score_against(ours, WWE_TARGET)
    published_summary = {}
    for name, ref in PUBLISHED_BASELINES.items():
        s = score_against(ours, ref)
        published_summary[name] = {
            "wins": s["wins"],
            "ties": s["ties"],
            "total": s["total"],
            "win_rate": s["win_rate"],
            "wins_ex_uiqm": s["wins_ex_uiqm"],
            "total_ex_uiqm": s["total_ex_uiqm"],
            "win_rate_ex_uiqm": s["win_rate_ex_uiqm"],
        }
    payload = {
        "model": model_label,
        "checkpoint_policy": ckpt_policy,
        "target_baseline": "WWE-UIE(WACV-2026) [734,051 params, 6.2507G FLOPs, 17.583 ms/img]",
        **wwe_res,
        "vs_all_published": published_summary,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["v4b", "v12", "v13", "v13b", "v14", "v15"])
    ap.add_argument("--speed_json", default="outputs/speed_benchmark.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.mode == "v4b":
        sr = _find_speed_entry(args.speed_json, "SeaSlice-Pro")
        ours = _extract_v4b_metrics("outputs/versions/v4b_pro_296k_spectral_reg/eval_256.json", sr)
        out = args.out or "outputs/versions/v4b_pro_296k_spectral_reg/scorecard_vs_wwe.json"
        res = build_scorecard(
            "v4b_pro_296k_spectral_reg",
            "v4b historical baseline (uieb_best_ssim for UIEB, best.pt for others; match eval_256.json)",
            ours,
            out,
        )
    elif args.mode == "v12":
        d = "outputs/versions/v12_closedloop_ortho"
        sr = _find_speed_entry(args.speed_json, "v12-ClosedLoopOrtho")
        ours = _extract_standard_metrics(
            _load_json(os.path.join(d, "uieb", "eval_full.json")),
            _load_json(os.path.join(d, "lsui", "eval_full.json")),
            _load_json(os.path.join(d, "ufo_cont", "eval_full.json")),
            _load_json(os.path.join(d, "euvp_s", "eval_full.json")),
            _load_json(os.path.join(d, "euvp_d", "eval_full.json")),
            sr,
        )
        out = args.out or os.path.join(d, "scorecard_vs_wwe.json")
        res = build_scorecard(
            "v12_closedloop_ortho",
            "strict best.pt from eval_full.json (no best_ssim cherry-picking)",
            ours,
            out,
        )
    else:
        if args.mode == "v14":
            d = "outputs/versions/v14_spectral_closedloop_ortho"
            sr = _find_speed_entry(args.speed_json, "v14-SpectralClosedLoopOrtho")
            label = "v14_spectral_closedloop_ortho"
        if args.mode == "v15":
            d = "outputs/versions/v15_turbo_spectral_ortho"
            sr = _find_speed_entry(args.speed_json, "v15-TurboSpectralOrtho")
            label = "v15_turbo_spectral_ortho"
        else:
            d = (
                "outputs/versions/v13b_fast_closedloop_ortho"
                if args.mode == "v13b"
                else "outputs/versions/v13_fast_closedloop_ortho"
            )
            sr = _find_speed_entry(args.speed_json, "v13-FastClosedLoopOrtho")
            label = f"{args.mode}_fast_closedloop_ortho"
        ours = _extract_standard_metrics(
            _load_json(os.path.join(d, "eval_uieb.json")),
            _load_json(os.path.join(d, "eval_lsui.json")),
            _load_json(os.path.join(d, "eval_ufo.json")),
            _load_json(os.path.join(d, "eval_euvp_s.json")),
            _load_json(os.path.join(d, "eval_euvp_d.json")),
            sr,
        )
        out = args.out or os.path.join(d, "scorecard_vs_wwe.json")
        res = build_scorecard(
            label,
            "strict best.pt across all 5 single-dataset trainings (no best_ssim cherry-picking)",
            ours,
            out,
        )

    print(
        f"[{res['model']}] vs WWE-UIE: {res['wins']}/{res['total']} ({res['win_rate']*100:.1f}%) "
        f"| ex-UIQM: {res['wins_ex_uiqm']}/{res['total_ex_uiqm']} ({res['win_rate_ex_uiqm']*100:.1f}%) -> {out}"
    )


if __name__ == "__main__":
    main()
