"""Generate scripts/export_v13b_excel.py from export_v12_excel.py (v12 file left untouched)."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "export_v12_excel.py"), encoding="utf-8").read()

# 1) Replace load_v12() with load_v13b()
start = src.index("def load_v12():")
end = src.index("# Style indices in styles.xml:")
new_loader = '''def load_v12():
    """Loads SeaSlice-v13b (FastClosedLoopOrtho) results (name kept for template compatibility)."""
    d = os.path.join(ROOT, "outputs", "versions", "v13b_fast_closedloop_ortho")
    ev_uieb = _load_json(os.path.join(d, "eval_uieb.json"))
    ev_uieb_tta = _load_json(os.path.join(d, "eval_uieb_tta.json"))
    ev_lsui = _load_json(os.path.join(d, "eval_lsui.json"))
    ev_ufo = _load_json(os.path.join(d, "eval_ufo.json"))
    ev_es = _load_json(os.path.join(d, "eval_euvp_s.json"))
    ev_ed = _load_json(os.path.join(d, "eval_euvp_d.json"))
    sc_wwe = _load_json(os.path.join(d, "scorecard_vs_wwe.json"))
    ds_res = _load_json(os.path.join(d, "downstream", "downstream_results.json"))
    sb = _load_json(os.path.join(ROOT, "outputs", "speed_benchmark.json"))
    ca = _load_json(os.path.join(ROOT, "outputs", "controllability_audit.json"))

    sr = next(r for r in sb if r["name"] == "v13-FastClosedLoopOrtho")
    cr = next(r for r in ca["results"] if r["label"] == "v13b_fast_closedloop_ortho")

    p_uieb = ev_uieb["paired"]["uieb"]
    p_lsui = ev_lsui["paired"]["lsui"]
    p_ufo = ev_ufo["paired"]["ufo"]
    p_es = ev_es["paired"]["euvp_s"]
    p_ed = ev_ed["paired"]["euvp_d"]
    u_ch60 = ev_uieb["unpaired"]["ch60"]
    u_u45 = ev_uieb["unpaired"]["u45"]

    paired_v12 = [
        p_uieb["ssim"], p_uieb["psnr"], p_uieb["mse"],
        p_lsui["ssim"], p_lsui["psnr"], p_lsui["mse"],
        p_ufo["ssim"], p_ufo["psnr"], p_ufo["mse"],
        p_es["ssim"], p_es["psnr"], p_es["mse"], p_es["uiqm"], p_es["uciqe"],
        p_ed["ssim"], p_ed["psnr"], p_ed["mse"], p_ed["uiqm"], p_ed["uciqe"],
    ]
    unpaired_v12 = [
        u_ch60["uciqe"], u_ch60["niqe"], None, u_ch60["entropy"], u_ch60["uiqm"],
        u_u45["uciqe"], u_u45["niqe"], None, u_u45["entropy"], u_u45["uiqm"],
    ]
    eff_v12 = [
        int(sr["params"]),
        round(float(sr["macs_256_G"]) * 2.0, 4),
        round(float(sr["resolutions"]["fp32"]["256x256"]["ms"]) / 1000.0, 6),
    ]
    return {
        "paired": paired_v12,
        "unpaired": unpaired_v12,
        "eff": eff_v12,
        "scorecard": sc_wwe,
        "speed": sr,
        "ctrl": cr,
        "ev_uieb": ev_uieb,
        "ev_uieb_tta": ev_uieb_tta,
        "downstream": ds_res,
    }


'''
src = src[:start] + new_loader + src[end:]

# 2) Output paths / docstring / labels
src = src.replace("UIE-data_with_SeaSlice_v12.xlsx", "UIE-data_with_SeaSlice_v13b.xlsx")
src = src.replace("SeaSlice-v12", "SeaSlice-v13b")
src = src.replace("v12_Summary_Scorecard", "v13b_Summary_Scorecard")
src = src.replace("(293.0K Params)", "(296.7K Params)")
src = src.replace("Baseline Params / v12 Params", "Baseline Params / v13b Params")
src = src.replace("Delta (v12 - WWE)", "Delta (v13b - WWE)")
src = src.replace("v12 Rank (/10)", "v13b Rank (/10)")
src = src.replace("(/10 Published+v12)", "(/10 Published+v13b)")
src = src.replace(
    "4K fp16: 5295.5 MB (2244 ms, NO OOM); 1080p fp16: 509.8 ms (1341 MB); ORL=0.0149, PTR_sub=1.0000",
    "1080p fp16: 351.7 ms (1408 MB); standalone 4K fp16 5549.6 MB / fp32 7163 MB (no OOM); ORL=4e-6, PTR_sub=1.0000",
)
src = src.replace(
    '"62x lower than v10 (0.9233) & 57x lower than v4b (0.8458)"',
    '"vs v12 0.014851 / v10 0.9233 / v4b 0.8458 (>3700x lower than v12)"',
)
src = re.sub(
    r'\(\"4K UHD \(3840x2160\) fp16 Inference\".*?\),\n',
    '("4K UHD (3840x2160) Inference (standalone)", "fp16 5549.6 MB / fp32 7163 MB", "Runs 4K natively on 8GB laptop GPU without OOM"),\n',
    src,
    flags=re.S,
)

# 3) Replace downstream sheet block
ds_start = src.index("    s5 = SheetBuilder(\"Downstream_UIE_Ref\"")
ds_end = src.index("    sheets = [s1, s2, s3, s4, s5]")
new_ds = '''    s5 = SheetBuilder("Downstream_Tasks", freeze_row=3, freeze_col=1)
    dsr = v12["downstream"]
    s5.set_merged(1, 1, 1, 7, "Downstream Tasks: UIE-data Reference (Sheets 5 & 6) + SeaSlice-v13b Local Validation (uieb/best.pt, fp32, no-TTA)", 1)
    s5.set_merged(2, 1, 2, 5, "Object Detection — UIE-data Reference (Sheet 5)", 2)
    s5.set_merged(2, 6, 2, 7, "SIFT Keypoints — UIE-data Reference (Sheet 6)", 2)
    for idx, h in enumerate(["Model", "Precision↑", "Recall↑", "mAP50↑", "mAP50:95↑", "Model", "Keypoints↑"], start=1):
        s5.set(3, idx, h, 3)
    for ri in range(max(len(det_rows), len(kp_rows))):
        rr = ri + 4
        if ri < len(det_rows):
            dm, dvals = det_rows[ri]
            s5.set(rr, 1, dm, 6 if "MambaCue" in dm else 4)
            for ci, dv in enumerate(dvals):
                s5.set(rr, ci + 2, round(dv, 4) if dv is not None else "—", 33 if "MambaCue" in dm else 7)
        if ri < len(kp_rows):
            km, kv = kp_rows[ri]
            s5.set(rr, 6, km, 6 if "MambaCue" in km else 4)
            s5.set(rr, 7, round(kv, 2) if kv is not None else "—", 34 if "MambaCue" in km else 11)

    r_cur = 4 + max(len(det_rows), len(kp_rows)) + 1
    det = dsr["duo_detection"]
    s5.set_merged(r_cur, 1, r_cur, 9, "Table D1: Local DUO Detection (random 320 train / 80 test, seed 42, YOLOv5s yolov5su.pt, 300 ep, bs 16, 640x640) — NOT directly comparable to Sheet 5 protocol", 2)
    r_cur += 1
    for idx, h in enumerate(["Input", "Precision↑", "Recall↑", "mAP50↑", "mAP50:95↑", "holothurian AP50", "echinus AP50", "scallop AP50", "starfish AP50"], start=1):
        s5.set(r_cur, idx, h, 3)
    r_cur += 1
    for label, key, name_style, num_style in [("Original (Local 320/80)", "original", 4, 7), ("SeaSlice-v13b (Ours, UIEB best.pt)", "v13b_uieb", 5, 10)]:
        rr = det[key]
        s5.set(r_cur, 1, label, name_style)
        for ci, k in enumerate(["precision", "recall", "map50", "map50_95"], start=2):
            s5.set(r_cur, ci, rr[k], num_style)
        for ci, cname in enumerate(["holothurian", "echinus", "scallop", "starfish"], start=6):
            s5.set(r_cur, ci, rr["per_class"][cname]["ap50"], num_style)
        r_cur += 1
    dl = det["delta_v13b_minus_orig"]
    s5.set(r_cur, 1, "Delta (v13b - Original)", 4)
    for ci, k in enumerate(["precision", "recall", "map50", "map50_95"], start=2):
        s5.set(r_cur, ci, dl[k], 7)
    r_cur += 2

    s5.set_merged(r_cur, 1, r_cur, 9, "Table D2: Canny (5x5 Gaussian, 50/150) & SIFT (grayscale) — native resolution, Original vs SeaSlice-v13b", 2)
    r_cur += 1
    for idx, h in enumerate(["Dataset", "N", "Canny px Orig", "Canny px v13b", "Canny Gain %", "SIFT Orig", "SIFT v13b", "SIFT Gain %"], start=1):
        s5.set(r_cur, idx, h, 3)
    r_cur += 1
    for mode_key, mode_label in [("native", "Native"), ("256x256", "256x256")]:
        blk = dsr["canny_sift"][mode_key]
        for dname, dv in blk["datasets"].items():
            s5.set(r_cur, 1, f"{dname} ({mode_label})", 4)
            s5.set(r_cur, 2, dv["n"], 15)
            s5.set(r_cur, 3, dv["canny"]["original_edge_pixels"], 11)
            s5.set(r_cur, 4, dv["canny"]["v13b_edge_pixels"], 14)
            s5.set(r_cur, 5, dv["canny"]["edge_pixels_gain_pct"], 11)
            s5.set(r_cur, 6, dv["sift"]["original_keypoints"], 11)
            s5.set(r_cur, 7, dv["sift"]["v13b_keypoints"], 14)
            s5.set(r_cur, 8, dv["sift"]["gain_pct"], 11)
            r_cur += 1
        pooled = blk["summary"]["pooled_all_images"]
        s5.set(r_cur, 1, f"Pooled ({mode_label})", 5)
        s5.set(r_cur, 2, pooled["n"], 15)
        s5.set(r_cur, 3, pooled["canny_edge_pixels_orig"], 11)
        s5.set(r_cur, 4, pooled["canny_edge_pixels_v13b"], 14)
        s5.set(r_cur, 5, pooled["canny_edge_pixels_gain_pct"], 11)
        s5.set(r_cur, 6, pooled["sift_kps_orig"], 11)
        s5.set(r_cur, 7, pooled["sift_kps_v13b"], 14)
        s5.set(r_cur, 8, pooled["sift_gain_pct"], 11)
        r_cur += 1
    r_cur += 1
    s5.set_merged(r_cur, 1, r_cur, 9, "Note: Sheet-6 published keypoints use an unknown dataset/resolution protocol; compare SeaSlice-v13b only against the locally measured Original row.", 32)
    s5.col_widths[1] = 34
    s5.col_widths[6] = 28

'''
src = src[:ds_start] + new_ds + src[ds_end:]

out = os.path.join(HERE, "export_v13b_excel.py")
open(out, "w", encoding="utf-8").write(src)
print("Wrote", out)
