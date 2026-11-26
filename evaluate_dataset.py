"""Replikasi eksperimen PCD 2026 menggunakan LOL eval15.

Penggunaan:
    python evaluate_dataset.py
    python evaluate_dataset.py --full

Mode default menghitung metrik metode usulan pada 15 pasangan gambar.
Mode --full juga membandingkan Gamma Fixed, CLAHE, MSR, MSRCR dan melakukan
uji ablasi, kemudian mengekspor CSV / gambar untuk bahan laporan IEEE.
Waktu eksekusi bergantung pada komputer dan bukan nilai tetap dokumen handover.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pipeline import (
    enhance_lowlight_cctv, calc_sd, calc_ie, calc_ag, calc_psnr, calc_ssim
)

ROOT = Path(__file__).resolve().parent
LOW = ROOT / "samples" / "eval15" / "low"
HIGH = ROOT / "samples" / "eval15" / "high"


def method_gamma_fixed(img: np.ndarray, gamma: float = 0.4) -> np.ndarray:
    norm = img.astype(np.float32) / 255.0
    return np.clip(np.power(norm, gamma) * 255.0, 0, 255).astype(np.uint8)


def method_clahe_only(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)


def method_msr(img: np.ndarray, scales=(15, 80, 250)) -> np.ndarray:
    img_f = img.astype(np.float64) + 1.0
    retinex = np.zeros_like(img_f)
    for sigma in scales:
        blur = cv2.GaussianBlur(img_f, (0, 0), sigma)
        retinex += (np.log10(img_f) - np.log10(blur + 1e-6)) / len(scales)
    out = np.zeros_like(img)
    for c in range(3):
        ch = retinex[:, :, c]
        ch_norm = (ch - ch.min()) / (ch.max() - ch.min() + 1e-6) * 255.0
        out[:, :, c] = np.clip(ch_norm, 0, 255).astype(np.uint8)
    return out


def method_msrcr(img: np.ndarray, scales=(15, 80, 250)) -> np.ndarray:
    img_f = img.astype(np.float64) + 1.0
    retinex = np.zeros_like(img_f)
    for sigma in scales:
        blur = cv2.GaussianBlur(img_f, (0, 0), sigma)
        retinex += (np.log10(img_f) - np.log10(blur + 1e-6)) / len(scales)
    sum_rgb = np.sum(img_f, axis=2, keepdims=True)
    color_restoration = 46.0 * (np.log10(125.0 * img_f) - np.log10(sum_rgb + 1e-6))
    msrcr = retinex * color_restoration
    out = np.zeros_like(img)
    for c in range(3):
        ch = msrcr[:, :, c]
        low_val, high_val = np.percentile(ch, 1), np.percentile(ch, 99)
        ch_clip = np.clip(ch, low_val, high_val)
        ch_norm = (ch_clip - low_val) / (high_val - low_val + 1e-6) * 255.0
        out[:, :, c] = np.clip(ch_norm, 0, 255).astype(np.uint8)
    return out


def metric_row(image: np.ndarray, gt: np.ndarray) -> dict:
    return {
        "SD": calc_sd(image),
        "IE": calc_ie(image),
        "AG": calc_ag(image),
        "PSNR (dB)": calc_psnr(image, gt),
        "SSIM": calc_ssim(image, gt),
    }


def dataset_pairs() -> list[tuple[Path, Path]]:
    lows = sorted(LOW.glob("*.png"))
    if not lows:
        raise FileNotFoundError("Dataset LOL eval15 tidak ditemukan di samples/eval15/low")
    pairs = [(p, HIGH / p.name) for p in lows]
    missing = [str(h) for _, h in pairs if not h.exists()]
    if missing:
        raise FileNotFoundError(f"Ground truth tidak ditemukan: {missing}")
    return pairs


def evaluate_quick(outdir: Path):
    rows = []
    for low, high in dataset_pairs():
        inp, ref = cv2.imread(str(low)), cv2.imread(str(high))
        t0 = time.perf_counter()
        result = enhance_lowlight_cctv(inp)["final_bgr"]
        elapsed = (time.perf_counter() - t0) * 1000
        rows.append({"File": low.name, **metric_row(result, ref), "Waktu (ms)": elapsed})
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "tabel_per_citra_proposed.csv", index=False, float_format="%.4f")
    print("\nHASIL METODE USULAN, RATA-RATA", len(df), "CITRA")
    print(df.drop(columns="File").mean().round(4).to_string())
    print("\nData per citra disimpan ke:", outdir / "tabel_per_citra_proposed.csv")


def evaluate_full(outdir: Path) -> None:
    pairs = dataset_pairs()
    methods = {
        "1. Input Low-Light": lambda im: im,
        "2. Gamma (gamma=0.4)": method_gamma_fixed,
        "3. CLAHE (LAB)": method_clahe_only,
        "4. MSR": method_msr,
        "5. MSRCR": method_msrcr,
        "6. Proposed (Ours)": lambda im: enhance_lowlight_cctv(im)["final_bgr"],
    }
    comp_rows = []
    for method, fn in methods.items():
        records = []
        for low, high in pairs:
            inp, ref = cv2.imread(str(low)), cv2.imread(str(high))
            t0 = time.perf_counter()
            result = fn(inp)
            dt = (time.perf_counter() - t0) * 1000
            records.append({**metric_row(result, ref), "Waktu (ms)": dt})
        avg = pd.DataFrame(records).mean().to_dict()
        comp_rows.append({"Metode": method, **avg})
        print(f"Selesai: {method}")
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(outdir / "tabel_komparasi_metode.csv", index=False, float_format="%.4f")
    print("\nPERBANDINGAN METODE\n", df_comp.round(4).to_string(index=False))

    stages = {
        "Stage 0: Input Awal": lambda res: cv2.cvtColor(res["original_rgb"], cv2.COLOR_RGB2BGR),
        "Stage 1: +Adaptive Gamma": lambda res: cv2.cvtColor(res["rgb_after_gamma"], cv2.COLOR_RGB2BGR),
        "Stage 2: +CLAHE (LAB)": lambda res: cv2.cvtColor(res["rgb_after_clahe"], cv2.COLOR_RGB2BGR),
        "Stage 3: +Bilateral Filter": lambda res: res["final_bgr"],
    }
    ablation_rows = []
    for name, fn in stages.items():
        records = []
        for low, high in pairs:
            inp, ref = cv2.imread(str(low)), cv2.imread(str(high))
            res = enhance_lowlight_cctv(inp)
            records.append(metric_row(fn(res), ref))
        ablation_rows.append({"Tahap Pipeline": name, **pd.DataFrame(records).mean().to_dict()})
    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(outdir / "tabel_uji_ablasi.csv", index=False, float_format="%.4f")
    print("\nUJI ABLASI\n", df_abl.round(4).to_string(index=False))

    sample_ids = [0, 5, 10] if len(pairs) >= 11 else list(range(min(3, len(pairs))))
    fig, axs = plt.subplots(len(sample_ids), 7, figsize=(21, 3 * len(sample_ids)), squeeze=False)
    titles = ["Input", "Gamma", "CLAHE", "MSR", "MSRCR", "Proposed", "Ground Truth"]
    for r, idx in enumerate(sample_ids):
        low, high = pairs[idx]
        inp, ref = cv2.imread(str(low)), cv2.imread(str(high))
        outputs = [inp, method_gamma_fixed(inp), method_clahe_only(inp),
                   method_msr(inp), method_msrcr(inp),
                   enhance_lowlight_cctv(inp)["final_bgr"], ref]
        for c, arr in enumerate(outputs):
            axs[r, c].imshow(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
            if r == 0:
                axs[r, c].set_title(titles[c])
            axs[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(outdir / "gambar_komparasi_ieee.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nHasil full tersimpan pada:", outdir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluasi metode PCD terhadap LOL eval15")
    parser.add_argument("--full", action="store_true", help="Jalankan baseline dan uji ablasi")
    parser.add_argument("--output", default="hasil_evaluasi", help="Folder hasil CSV/PNG")
    args = parser.parse_args()
    dest = ROOT / args.output
    dest.mkdir(parents=True, exist_ok=True)
    if args.full:
        evaluate_full(dest)
    else:
        evaluate_quick(dest)
