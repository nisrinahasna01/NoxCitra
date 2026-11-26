"""Pipeline PCD 2026: Adaptive Gamma -> CLAHE (LAB) -> Bilateral Filter.

Algoritma, nilai default, nama key, dan definisi metrik mengikuti dokumen
'Laporan Progres & Dokumentasi Teknis Handover (Tahap 1 & Tahap 2)'.
"""

from __future__ import annotations

import cv2
import numpy as np


def enhance_lowlight_cctv(
    image_bgr: np.ndarray,
    gamma_min: float = 0.25,
    gamma_max: float = 1.0,
    target_mean: float = 0.50,
    clahe_clip: float = 2.0,
    clahe_grid: tuple[int, int] = (8, 8),
    bilateral_d: int = 5,
    sigma_color: float = 35.0,
    sigma_space: float = 35.0,
) -> dict:
    """Tingkatkan pencahayaan dalam ruang CIE LAB; kembalikan hasil per tahap."""
    if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Input harus citra BGR dengan tiga kanal warna.")
    if image_bgr.dtype != np.uint8 or image_bgr.size == 0:
        raise ValueError("Input harus citra BGR uint8 yang tidak kosong.")
    if not 0 < target_mean < 1:
        raise ValueError("target_mean harus berada pada rentang (0, 1).")
    if gamma_min <= 0 or gamma_max < gamma_min:
        raise ValueError("Rentang gamma tidak valid.")
    if clahe_clip <= 0 or bilateral_d <= 0:
        raise ValueError("Parameter CLAHE / bilateral tidak valid.")

    # 1. BGR -> CIE LAB, simpan kanal kromatisitas A dan B.
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # 2. Adaptive Gamma pada kanal luminansi.
    l_norm = l_channel.astype(np.float32) / 255.0
    mean_luminance = float(np.mean(l_norm))
    if mean_luminance < target_mean:
        raw_gamma = np.log(target_mean) / np.log(mean_luminance + 1e-6)
        gamma = float(np.clip(raw_gamma, gamma_min, gamma_max))
    else:
        gamma = 1.0
    l_gamma_norm = np.power(l_norm, gamma)
    l_gamma = np.clip(l_gamma_norm * 255.0, 0, 255).astype(np.uint8)
    rgb_after_gamma = cv2.cvtColor(
        cv2.merge([l_gamma, a_channel, b_channel]), cv2.COLOR_LAB2RGB
    )

    # 3. CLAHE pada L sesudah gamma.
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
    l_clahe = clahe.apply(l_gamma)
    rgb_after_clahe = cv2.cvtColor(
        cv2.merge([l_clahe, a_channel, b_channel]), cv2.COLOR_LAB2RGB
    )

    # 4. Bilateral filter pada L, kemudian rekonstruksi BGR/RGB.
    l_bilateral = cv2.bilateralFilter(
        l_clahe, d=bilateral_d, sigmaColor=sigma_color, sigmaSpace=sigma_space
    )
    lab_final = cv2.merge([l_bilateral, a_channel, b_channel])
    final_bgr = cv2.cvtColor(lab_final, cv2.COLOR_LAB2BGR)
    final_rgb = cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB)
    original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    return {
        "original_rgb": original_rgb,
        "l_original": l_channel,
        "l_gamma": l_gamma,
        "rgb_after_gamma": rgb_after_gamma,
        "l_clahe": l_clahe,
        "rgb_after_clahe": rgb_after_clahe,
        "l_final": l_bilateral,
        "final_rgb": final_rgb,
        "final_bgr": final_bgr,
        "gamma_value": round(gamma, 4),
        "mean_luminance": round(mean_luminance, 4),
    }


def calc_sd(img_bgr: np.ndarray) -> float:
    """Standard deviation semua nilai kanal, pada rentang 0..1 (sesuai handover)."""
    return float(np.std(img_bgr.astype(np.float64) / 255.0))


def calc_ie(img_bgr: np.ndarray) -> float:
    """Information entropy rata-rata tiga kanal warna (sesuai handover)."""
    entropies = []
    for c in range(3):
        hist = cv2.calcHist([img_bgr], [c], None, [256], [0, 256]).ravel()
        prob = hist / (hist.sum() + 1e-12)
        prob = prob[prob > 0]
        entropies.append(-np.sum(prob * np.log2(prob)))
    return float(np.mean(entropies))


def calc_ag(img_bgr: np.ndarray) -> float:
    """Average gradient tiga kanal (sesuai handover)."""
    img = img_bgr.astype(np.float64)
    dx = img[:, 1:, :] - img[:, :-1, :]
    dy = img[1:, :, :] - img[:-1, :, :]
    grad = np.sqrt((dx[:-1, :, :] ** 2 + dy[:, :-1, :] ** 2) / 2.0)
    return float(np.mean(grad))


def calc_psnr(img_bgr: np.ndarray, ref_bgr: np.ndarray) -> float:
    """PSNR (dB) terhadap gambar referensi dengan dimensi identik."""
    _check_reference(img_bgr, ref_bgr)
    mse = np.mean((img_bgr.astype(np.float64) - ref_bgr.astype(np.float64)) ** 2)
    return 100.0 if mse == 0 else float(10.0 * np.log10((255.0 ** 2) / mse))


def calc_ssim(img_bgr: np.ndarray, ref_bgr: np.ndarray) -> float:
    """SSIM rata-rata pada tiga kanal, sesuai implementasi dokumen handover."""
    _check_reference(img_bgr, ref_bgr)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    img1, img2 = img_bgr.astype(np.float64), ref_bgr.astype(np.float64)
    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(img1 ** 2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 ** 2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(np.mean(ssim_map))


def _check_reference(img_bgr: np.ndarray, ref_bgr: np.ndarray) -> None:
    if img_bgr.shape != ref_bgr.shape:
        raise ValueError("Ukuran gambar dan referensi harus sama untuk PSNR/SSIM.")


def compute_image_metrics(img_bgr: np.ndarray, ref_bgr: np.ndarray | None = None) -> dict:
    """SD, IE, AG serta PSNR dan SSIM bila referensi valid tersedia."""
    metrics = {
        "SD": round(calc_sd(img_bgr), 4),
        "IE": round(calc_ie(img_bgr), 4),
        "AG": round(calc_ag(img_bgr), 4),
    }
    if ref_bgr is not None and img_bgr.shape == ref_bgr.shape:
        metrics["PSNR"] = round(calc_psnr(img_bgr, ref_bgr), 4)
        metrics["SSIM"] = round(calc_ssim(img_bgr, ref_bgr), 4)
    return metrics


def save_step_by_step_visualization(results: dict, output_path: str = "preview_tahap1.png") -> None:
    """Simpan grid 4 tahap dan 4 histogram pada resolusi 300 DPI."""
    import matplotlib.pyplot as plt

    stages_img = [
        ("0. Input Low-Light", results["original_rgb"]),
        (f"1. Adaptive Gamma (gamma={results['gamma_value']})", results["rgb_after_gamma"]),
        ("2. CLAHE (Ruang LAB)", results["rgb_after_clahe"]),
        ("3. Bilateral Filter (Final)", results["final_rgb"]),
    ]
    stages_l = [
        ("Histogram L Awal", results["l_original"]),
        ("Histogram L Gamma", results["l_gamma"]),
        ("Histogram L CLAHE", results["l_clahe"]),
        ("Histogram L Final", results["l_final"]),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for idx, (title, img) in enumerate(stages_img):
        axes[0, idx].imshow(img)
        axes[0, idx].set_title(title, fontsize=11, fontweight="bold")
        axes[0, idx].axis("off")
    for idx, (title, l_chan) in enumerate(stages_l):
        axes[1, idx].hist(l_chan.ravel(), bins=256, range=(0, 256), color="#2b5c8f")
        axes[1, idx].set_title(title, fontsize=10)
        axes[1, idx].set_xlim([0, 256])
        axes[1, idx].set_xlabel("Intensitas Kanal L")
        if idx == 0:
            axes[1, idx].set_ylabel("Jumlah Piksel")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
