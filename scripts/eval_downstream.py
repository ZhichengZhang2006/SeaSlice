"""
Downstream Task Validation for SeaSlice-v13b (UIEB best.pt checkpoint):
  1) Canny Edge Detection (5x5 Gaussian, low=50, high=150) on U45, CH60, EUVP
  2) SIFT Keypoint Detection (grayscale OpenCV SIFT) on U45, CH60, EUVP
  3) DUO Object Detection (YOLOv5s, 320 train / 80 test, 300 epochs, bs=16, 640x640)

Runs enhancement strictly in fp32 (net.eval(), zero tt_offset), frees GPU memory
before YOLOv5s training, validates both trained best.pt checkpoints, saves
comparison visualizations, writes downstream_results.json, and stamps
DOWNSTREAM_DONE.flag on completion.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.eval import load_checkpoint  # noqa: E402

DUO_ROOT = Path(r"D:\DataSet\DUO\DUO")
UNPAIRED_DIRS = {
    "U45": Path(r"D:\DataSet\UnderWaterDataset\U45\test"),
    "CH60": Path(r"D:\DataSet\UnderWaterDataset\CH60\test"),
    "EUVP": Path(r"D:\DataSet\UnderWaterDataset\EUVP\test"),
}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def _read_rgb_u8(path: str) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resize_square_rgb(rgb: np.ndarray, size: int = 256) -> np.ndarray:
    if rgb.shape[:2] == (size, size):
        return rgb
    interp = cv2.INTER_AREA if min(rgb.shape[:2]) >= size else cv2.INTER_CUBIC
    return cv2.resize(rgb, (size, size), interpolation=interp)


def enhance_rgb_u8(net, rgb_u8: np.ndarray, dev: str) -> np.ndarray:
    """Enhance an HxWx3 uint8 RGB image in strict fp32 while preserving exact HxW."""
    if hasattr(net, "tt_offset"):
        net.tt_offset.zero_()
    t = (
        torch.from_numpy(np.ascontiguousarray(rgb_u8))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=dev, dtype=torch.float32)
        / 255.0
    )
    with torch.inference_mode():
        out, _ = net(t)
    if not torch.isfinite(out).all():
        raise FloatingPointError("Non-finite output tensor encountered during enhancement")
    out_u8 = np.rint(out[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    del t, out
    if dev == "cuda" and (rgb_u8.shape[0] * rgb_u8.shape[1] > 2_500_000):
        torch.cuda.empty_cache()
    if out_u8.shape != rgb_u8.shape:
        raise ValueError(f"Enhanced shape {out_u8.shape} != input shape {rgb_u8.shape}")
    return out_u8


def _banner_panel(rgb: np.ndarray, text: str, max_h: int = 384) -> np.ndarray:
    h, w = rgb.shape[:2]
    if h != max_h:
        nw = max(64, int(round(w * (max_h / float(h)))))
        interp = cv2.INTER_AREA if h > max_h else cv2.INTER_CUBIC
        rgb = cv2.resize(rgb, (nw, max_h), interpolation=interp)
    out = np.ascontiguousarray(rgb)
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (18, 22, 28), -1)
    cv2.putText(out, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _compute_canny_sift(rgb_u8: np.ndarray, sift) -> Tuple[np.ndarray, np.ndarray, list, int, float, int]:
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edge_px = int((edges > 0).sum())
    edge_pct = float((edges > 0).mean() * 100.0)
    kps = sift.detect(gray, None)
    return gray, edges, kps, edge_px, edge_pct, int(len(kps))


def eval_canny_and_sift(net, dev: str, out_dir: Path) -> dict:
    """Evaluate Canny (5x5, 50/150) and SIFT on U45, CH60, EUVP (native & 256x256)."""
    sift = cv2.SIFT_create()
    vis_canny_dir = out_dir / "vis_canny"
    vis_sift_dir = out_dir / "vis_sift"
    vis_canny_dir.mkdir(parents=True, exist_ok=True)
    vis_sift_dir.mkdir(parents=True, exist_ok=True)

    results = {"native": {"datasets": {}}, "256x256": {"datasets": {}}}
    pooled = {
        "native": {"orig_edge_px": [], "enh_edge_px": [], "orig_edge_pct": [], "enh_edge_pct": [], "orig_sift": [], "enh_sift": []},
        "256x256": {"orig_edge_px": [], "enh_edge_px": [], "orig_edge_pct": [], "enh_edge_pct": [], "orig_sift": [], "enh_sift": []},
    }

    for ds_name, ds_path in UNPAIRED_DIRS.items():
        files = sorted(f for f in os.listdir(ds_path) if f.lower().endswith(IMG_EXTS))
        vis_indices = {0, len(files) // 2}
        per_mode = {
            "native": {"orig_edge_px": [], "enh_edge_px": [], "orig_edge_pct": [], "enh_edge_pct": [], "orig_sift": [], "enh_sift": []},
            "256x256": {"orig_edge_px": [], "enh_edge_px": [], "orig_edge_pct": [], "enh_edge_pct": [], "orig_sift": [], "enh_sift": []},
        }

        for idx, fname in enumerate(files):
            fpath = ds_path / fname
            rgb_nat = _read_rgb_u8(str(fpath))
            enh_nat = enhance_rgb_u8(net, rgb_nat, dev)

            rgb_256 = _resize_square_rgb(rgb_nat, 256)
            enh_256 = enhance_rgb_u8(net, rgb_256, dev)

            for mode, o_img, e_img in [("native", rgb_nat, enh_nat), ("256x256", rgb_256, enh_256)]:
                _, o_ed, o_kp, o_px, o_pct, o_sk = _compute_canny_sift(o_img, sift)
                _, e_ed, e_kp, e_px, e_pct, e_sk = _compute_canny_sift(e_img, sift)
                for target in (per_mode[mode], pooled[mode]):
                    target["orig_edge_px"].append(o_px)
                    target["enh_edge_px"].append(e_px)
                    target["orig_edge_pct"].append(o_pct)
                    target["enh_edge_pct"].append(e_pct)
                    target["orig_sift"].append(o_sk)
                    target["enh_sift"].append(e_sk)

                if mode == "native" and idx in vis_indices:
                    stem = Path(fname).stem
                    o_ed_rgb = cv2.cvtColor(o_ed, cv2.COLOR_GRAY2RGB)
                    e_ed_rgb = cv2.cvtColor(e_ed, cv2.COLOR_GRAY2RGB)
                    canny_grid = np.concatenate(
                        [
                            _banner_panel(o_img, f"Original ({ds_name})"),
                            _banner_panel(o_ed_rgb, f"Canny Orig: {o_px} px ({o_pct:.2f}%)"),
                            _banner_panel(e_img, "SeaSlice-v13b (UIEB)"),
                            _banner_panel(e_ed_rgb, f"Canny v13b: {e_px} px ({e_pct:.2f}%)"),
                        ],
                        axis=1,
                    )
                    cv2.imwrite(str(vis_canny_dir / f"{ds_name}_{stem}_canny.png"), cv2.cvtColor(canny_grid, cv2.COLOR_RGB2BGR))

                    o_kp_bgr = cv2.drawKeypoints(
                        cv2.cvtColor(o_img, cv2.COLOR_RGB2BGR),
                        o_kp,
                        None,
                        color=(0, 255, 180),
                        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
                    )
                    e_kp_bgr = cv2.drawKeypoints(
                        cv2.cvtColor(e_img, cv2.COLOR_RGB2BGR),
                        e_kp,
                        None,
                        color=(0, 255, 180),
                        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
                    )
                    sift_grid = np.concatenate(
                        [
                            _banner_panel(cv2.cvtColor(o_kp_bgr, cv2.COLOR_BGR2RGB), f"Original SIFT: {o_sk} kps"),
                            _banner_panel(cv2.cvtColor(e_kp_bgr, cv2.COLOR_BGR2RGB), f"SeaSlice-v13b SIFT: {e_sk} kps"),
                        ],
                        axis=1,
                    )
                    cv2.imwrite(str(vis_sift_dir / f"{ds_name}_{stem}_sift.png"), cv2.cvtColor(sift_grid, cv2.COLOR_RGB2BGR))

        for mode in ("native", "256x256"):
            pm = per_mode[mode]
            o_px_m = float(np.mean(pm["orig_edge_px"]))
            e_px_m = float(np.mean(pm["enh_edge_px"]))
            o_pct_m = float(np.mean(pm["orig_edge_pct"]))
            e_pct_m = float(np.mean(pm["enh_edge_pct"]))
            o_sk_m = float(np.mean(pm["orig_sift"]))
            e_sk_m = float(np.mean(pm["enh_sift"]))
            results[mode]["datasets"][ds_name] = {
                "n": len(files),
                "canny": {
                    "original_edge_pixels": round(o_px_m, 2),
                    "v13b_edge_pixels": round(e_px_m, 2),
                    "edge_pixels_gain_pct": round((e_px_m - o_px_m) / max(o_px_m, 1e-6) * 100.0, 2),
                    "original_edge_density_pct": round(o_pct_m, 3),
                    "v13b_edge_density_pct": round(e_pct_m, 3),
                },
                "sift": {
                    "original_keypoints": round(o_sk_m, 2),
                    "v13b_keypoints": round(e_sk_m, 2),
                    "delta": round(e_sk_m - o_sk_m, 2),
                    "gain_pct": round((e_sk_m - o_sk_m) / max(o_sk_m, 1e-6) * 100.0, 2),
                },
            }
            print(
                f"[Canny+SIFT {mode:7s} {ds_name:4s} n={len(files):3d}] "
                f"Canny px: {o_px_m:.1f} -> {e_px_m:.1f} ({results[mode]['datasets'][ds_name]['canny']['edge_pixels_gain_pct']:+.2f}%) | "
                f"SIFT kps: {o_sk_m:.2f} -> {e_sk_m:.2f} ({results[mode]['datasets'][ds_name]['sift']['gain_pct']:+.2f}%)"
            )

    for mode in ("native", "256x256"):
        ds_dict = results[mode]["datasets"]
        ds_keys = list(ds_dict.keys())
        p = pooled[mode]
        unweighted_sift_orig = float(np.mean([ds_dict[k]["sift"]["original_keypoints"] for k in ds_keys]))
        unweighted_sift_v13b = float(np.mean([ds_dict[k]["sift"]["v13b_keypoints"] for k in ds_keys]))
        unweighted_canny_orig = float(np.mean([ds_dict[k]["canny"]["original_edge_density_pct"] for k in ds_keys]))
        unweighted_canny_v13b = float(np.mean([ds_dict[k]["canny"]["v13b_edge_density_pct"] for k in ds_keys]))

        pooled_sift_orig = float(np.mean(p["orig_sift"]))
        pooled_sift_v13b = float(np.mean(p["enh_sift"]))
        pooled_px_orig = float(np.mean(p["orig_edge_px"]))
        pooled_px_v13b = float(np.mean(p["enh_edge_px"]))
        results[mode]["summary"] = {
            "unweighted_3dataset_mean": {
                "canny_edge_density_orig_pct": round(unweighted_canny_orig, 3),
                "canny_edge_density_v13b_pct": round(unweighted_canny_v13b, 3),
                "sift_kps_orig": round(unweighted_sift_orig, 2),
                "sift_kps_v13b": round(unweighted_sift_v13b, 2),
                "sift_gain_pct": round((unweighted_sift_v13b - unweighted_sift_orig) / max(unweighted_sift_orig, 1e-6) * 100.0, 2),
            },
            "pooled_all_images": {
                "n": len(p["orig_sift"]),
                "canny_edge_pixels_orig": round(pooled_px_orig, 2),
                "canny_edge_pixels_v13b": round(pooled_px_v13b, 2),
                "canny_edge_pixels_gain_pct": round((pooled_px_v13b - pooled_px_orig) / max(pooled_px_orig, 1e-6) * 100.0, 2),
                "sift_kps_orig": round(pooled_sift_orig, 2),
                "sift_kps_v13b": round(pooled_sift_v13b, 2),
                "sift_gain_pct": round((pooled_sift_v13b - pooled_sift_orig) / max(pooled_sift_orig, 1e-6) * 100.0, 2),
            },
        }
    return results


def _rgb_sha256(path: Path) -> Tuple[str, Tuple[int, int]]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        sz = rgb.size
        digest = hashlib.sha256(str(sz).encode() + rgb.tobytes()).hexdigest()
    return digest, sz


def _build_duo_candidates(split: str, category_map: Dict[int, int]) -> List[dict]:
    ann_path = DUO_ROOT / "annotations" / f"instances_{split}.json"
    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    by_img = {}
    for ann in data["annotations"]:
        by_img.setdefault(ann["image_id"], []).append(ann)

    candidates = []
    for row in data["images"]:
        src = DUO_ROOT / "images" / split / row["file_name"]
        if not src.exists():
            continue
        w, h = int(row["width"]), int(row["height"])
        labels = []
        for box in by_img.get(row["id"], []):
            if box.get("ignore", 0) or box.get("iscrowd", 0):
                continue
            bx, by, bw, bh = map(float, box["bbox"])
            x0 = max(0.0, bx)
            y0 = max(0.0, by)
            x1 = min(float(w), bx + bw)
            y1 = min(float(h), by + bh)
            if x1 <= x0 or y1 <= y0:
                continue
            cid = category_map[int(box["category_id"])]
            cx = (x0 + x1) / 2.0 / float(w)
            cy = (y0 + y1) / 2.0 / float(h)
            nw = (x1 - x0) / float(w)
            nh = (y1 - y0) / float(h)
            labels.append([cid, cx, cy, nw, nh])
        if labels:
            candidates.append(
                {
                    "split_src": split,
                    "image_id": int(row["id"]),
                    "file_name": row["file_name"],
                    "source": str(src),
                    "width": w,
                    "height": h,
                    "labels": labels,
                }
            )
    candidates.sort(key=lambda r: (r["image_id"], r["file_name"]))
    return candidates


def prepare_duo_320_80(net, dev: str, out_dir: Path, seed: int = 42, n_train: int = 320, n_test: int = 80) -> dict:
    duo_dir = out_dir / "duo_data"
    manifest_path = duo_dir / "duo_320_80_manifest.json"
    orig_yaml = duo_dir / "original" / "dataset.yaml"
    enh_yaml = duo_dir / "v13b_uieb" / "dataset.yaml"

    if manifest_path.exists() and orig_yaml.exists() and enh_yaml.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if (
            len(list((duo_dir / "original" / "images" / "train").glob("*"))) == n_train
            and len(list((duo_dir / "original" / "images" / "val").glob("*"))) == n_test
            and len(list((duo_dir / "v13b_uieb" / "images" / "train").glob("*"))) == n_train
            and len(list((duo_dir / "v13b_uieb" / "images" / "val").glob("*"))) == n_test
        ):
            print(f"[DUO Export] Reusing existing verified 320/80 dataset under {duo_dir}")
            return manifest

    with open(DUO_ROOT / "annotations" / "instances_train.json", "r", encoding="utf-8") as f:
        train_meta = json.load(f)
    cats_sorted = sorted(train_meta["categories"], key=lambda c: int(c["id"]))
    category_map = {int(c["id"]): i for i, c in enumerate(cats_sorted)}
    names_map = {i: c["name"] for i, c in enumerate(cats_sorted)}

    test_cands = _build_duo_candidates("test", category_map)
    train_cands = _build_duo_candidates("train", category_map)

    rng = random.Random(seed)
    test_pool = list(test_cands)
    rng.shuffle(test_pool)
    selected_test = []
    test_hashes = set()
    for item in test_pool:
        h, sz = _rgb_sha256(Path(item["source"]))
        if sz != (item["width"], item["height"]) or h in test_hashes:
            continue
        item["rgb_sha256"] = h
        item["target_split"] = "val"
        selected_test.append(item)
        test_hashes.add(h)
        if len(selected_test) >= n_test:
            break

    train_pool = list(train_cands)
    rng.shuffle(train_pool)
    selected_train = []
    train_hashes = set()
    for item in train_pool:
        h, sz = _rgb_sha256(Path(item["source"]))
        if sz != (item["width"], item["height"]) or h in test_hashes or h in train_hashes:
            continue
        item["rgb_sha256"] = h
        item["target_split"] = "train"
        selected_train.append(item)
        train_hashes.add(h)
        if len(selected_train) >= n_train:
            break

    if len(selected_train) != n_train or len(selected_test) != n_test:
        raise RuntimeError(f"Failed to sample {n_train}/{n_test} DUO images (got {len(selected_train)}/{len(selected_test)})")

    rows = selected_train + selected_test
    for method in ("original", "v13b_uieb"):
        mdir = duo_dir / method
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            (mdir / sub).mkdir(parents=True, exist_ok=True)
        for idx, row in enumerate(rows):
            stem = f"{row['image_id']:06d}"
            img_out = mdir / "images" / row["target_split"] / f"{stem}.jpg"
            lbl_out = mdir / "labels" / row["target_split"] / f"{stem}.txt"
            if not img_out.exists():
                rgb = _read_rgb_u8(row["source"])
                if method == "v13b_uieb":
                    rgb = enhance_rgb_u8(net, rgb, dev)
                Image.fromarray(rgb).save(img_out, format="JPEG", quality=95, subsampling=0)
            lbl_lines = "\n".join(
                f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in row["labels"]
            )
            lbl_out.write_text(lbl_lines + "\n", encoding="utf-8")
            if (idx + 1) % 100 == 0 or idx + 1 == len(rows):
                print(f"[DUO Export {method}] {idx + 1}/{len(rows)}")

        ds_yaml = {
            "path": str(mdir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "names": names_map,
        }
        (mdir / "dataset.yaml").write_text(yaml.safe_dump(ds_yaml, sort_keys=False), encoding="utf-8")

    class_counts = {"train": {v: 0 for v in names_map.values()}, "val": {v: 0 for v in names_map.values()}}
    for row in rows:
        sp = row["target_split"]
        for b in row["labels"]:
            class_counts[sp][names_map[b[0]]] += 1

    manifest = {
        "seed": seed,
        "n_train": n_train,
        "n_test": n_test,
        "names": names_map,
        "class_box_counts": class_counts,
        "zero_hash_overlap": len(test_hashes.intersection(train_hashes)) == 0,
        "train_images": [{"image_id": r["image_id"], "file_name": r["file_name"], "n_boxes": len(r["labels"])} for r in selected_train],
        "test_images": [{"image_id": r["image_id"], "file_name": r["file_name"], "n_boxes": len(r["labels"])} for r in selected_test],
    }
    duo_dir.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[DUO Export] Done! Class box counts: {class_counts}")
    return manifest


def _resolve_yolo_weights(weights_arg: str) -> str:
    candidates = [
        Path(weights_arg),
        Path(ROOT) / weights_arg,
        Path(ROOT) / "weights" / weights_arg,
        Path(os.getcwd()) / weights_arg,
    ]
    for c in candidates:
        if c.exists():
            return str(c.resolve())
    return weights_arg


def train_and_eval_yolo(method: str, yaml_path: Path, yolo_proj: Path, weights: str, args) -> Tuple[dict, Path]:
    from ultralytics import YOLO

    run_name = f"duo_{method}_yolov5s"
    run_dir = yolo_proj / run_name
    best_pt = run_dir / "weights" / "best.pt"
    eval_cache = run_dir / "val_summary.json"

    if best_pt.exists() and eval_cache.exists():
        with open(eval_cache, "r", encoding="utf-8") as f:
            cached = json.load(f)
        print(f"[YOLOv5s {method}] Reusing completed run {best_pt}")
        return cached, best_pt

    t0 = time.perf_counter()
    model = YOLO(weights)
    model.train(
        data=str(yaml_path.resolve()),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=0,
        workers=2,
        seed=args.seed,
        deterministic=True,
        patience=0,
        cache="ram",
        project=str(yolo_proj.resolve()),
        name=run_name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    train_min = (time.perf_counter() - t0) / 60.0

    del model
    torch.cuda.empty_cache()

    val_model = YOLO(str(best_pt))
    metrics = val_model.val(
        data=str(yaml_path.resolve()),
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        split="val",
        workers=2,
        plots=False,
        verbose=False,
    )
    names = metrics.names
    ap50_cls = metrics.box.ap50
    ap_cls = metrics.box.ap
    per_class = {}
    for ci, cname in names.items():
        per_class[cname] = {
            "ap50": round(float(ap50_cls[ci]), 4),
            "ap50_95": round(float(ap_cls[ci]), 4),
        }

    summary = {
        "method": method,
        "best_pt": str(best_pt.resolve()),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "train_min": round(train_min, 2),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "per_class": per_class,
    }
    with open(eval_cache, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[YOLOv5s {method:9s}] P={summary['precision']:.4f} R={summary['recall']:.4f} "
        f"mAP50={summary['map50']:.4f} mAP50:95={summary['map50_95']:.4f} ({train_min:.1f} min)"
    )
    del val_model
    torch.cuda.empty_cache()
    return summary, best_pt


def save_duo_vis(out_dir: Path, manifest: dict, best_orig: Path, best_enh: Path, imgsz: int = 640):
    from ultralytics import YOLO

    vis_dir = out_dir / "vis_duo"
    vis_dir.mkdir(parents=True, exist_ok=True)
    m_orig = YOLO(str(best_orig))
    m_enh = YOLO(str(best_enh))

    test_items = manifest["test_images"]
    pick_idx = sorted(set(min(len(test_items) - 1, i * len(test_items) // 6) for i in range(6)))

    for idx in pick_idx:
        stem = f"{test_items[idx]['image_id']:06d}"
        p_orig = out_dir / "duo_data" / "original" / "images" / "val" / f"{stem}.jpg"
        p_enh = out_dir / "duo_data" / "v13b_uieb" / "images" / "val" / f"{stem}.jpg"
        r_orig = m_orig.predict(str(p_orig), imgsz=imgsz, conf=0.25, device=0, verbose=False)[0]
        r_enh = m_enh.predict(str(p_enh), imgsz=imgsz, conf=0.25, device=0, verbose=False)[0]
        img_o = cv2.cvtColor(r_orig.plot(), cv2.COLOR_BGR2RGB)
        img_e = cv2.cvtColor(r_enh.plot(), cv2.COLOR_BGR2RGB)
        grid = np.concatenate(
            [
                _banner_panel(img_o, f"Original ({len(r_orig.boxes)} dets)", max_h=440),
                _banner_panel(img_e, f"SeaSlice-v13b ({len(r_enh.boxes)} dets)", max_h=440),
            ],
            axis=1,
        )
        cv2.imwrite(str(vis_dir / f"duo_{stem}.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    del m_orig, m_enh
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        default=os.path.join(ROOT, "outputs", "versions", "v13b_fast_closedloop_ortho", "uieb", "best.pt"),
    )
    ap.add_argument(
        "--out_dir",
        default=os.path.join(ROOT, "outputs", "versions", "v13b_fast_closedloop_ortho", "downstream"),
    )
    ap.add_argument("--weights", default="yolov5su.pt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"=== Loading SeaSlice-v13b UIEB checkpoint: {args.ckpt} (fp32, dev={dev}) ===")
    net, margs = load_checkpoint(args.ckpt, dev)

    t0 = time.perf_counter()
    canny_sift_res = eval_canny_and_sift(net, dev, out_dir)
    manifest = prepare_duo_320_80(net, dev, out_dir, seed=args.seed, n_train=320, n_test=80)

    del net
    torch.cuda.empty_cache()
    print("[GPU] Freed SeaSlice-v13b enhancer memory prior to YOLOv5s training.")

    yolo_weights = _resolve_yolo_weights(args.weights)
    yolo_proj = out_dir / "yolo_runs"
    yolo_proj.mkdir(parents=True, exist_ok=True)

    res_orig, best_orig = train_and_eval_yolo("original", out_dir / "duo_data" / "original" / "dataset.yaml", yolo_proj, yolo_weights, args)
    res_v13b, best_v13b = train_and_eval_yolo("v13b_uieb", out_dir / "duo_data" / "v13b_uieb" / "dataset.yaml", yolo_proj, yolo_weights, args)

    save_duo_vis(out_dir, manifest, best_orig, best_v13b, imgsz=args.imgsz)

    sanity_warnings = []
    if res_orig["map50"] < 0.35:
        sanity_warnings.append(f"Original DUO mAP50={res_orig['map50']:.4f} < 0.35 (inspect label/class mapping)")

    final_summary = {
        "ckpt": str(Path(args.ckpt).resolve()),
        "model": margs.get("model"),
        "params": 296674,
        "total_min": round((time.perf_counter() - t0) / 60.0, 2),
        "canny_sift": canny_sift_res,
        "duo_detection": {
            "protocol": {
                "detector": os.path.basename(yolo_weights),
                "train_images": 320,
                "test_images": 80,
                "epochs": args.epochs,
                "batch_size": args.batch,
                "imgsz": args.imgsz,
                "seed": args.seed,
                "classes": manifest["names"],
                "class_box_counts": manifest["class_box_counts"],
                "zero_hash_overlap": manifest["zero_hash_overlap"],
            },
            "original": res_orig,
            "v13b_uieb": res_v13b,
            "delta_v13b_minus_orig": {
                "precision": round(res_v13b["precision"] - res_orig["precision"], 4),
                "recall": round(res_v13b["recall"] - res_orig["recall"], 4),
                "map50": round(res_v13b["map50"] - res_orig["map50"], 4),
                "map50_95": round(res_v13b["map50_95"] - res_orig["map50_95"], 4),
            },
        },
        "sanity_warnings": sanity_warnings,
    }
    with open(out_dir / "downstream_results.json", "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)

    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    (out_dir / "DOWNSTREAM_DONE.flag").write_text(f"COMPLETED {stamp}\n", encoding="utf-8")
    print(f"=== DOWNSTREAM VALIDATION COMPLETE ({final_summary['total_min']:.2f} min) ===")


if __name__ == "__main__":
    main()
