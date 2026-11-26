"""NoxCitra Studio — visual enhancement workspace for low-light CCTV.

Only the Streamlit interface is styled/reorganized here. The image enhancement
mathematics live unchanged in pipeline.py.
"""

from __future__ import annotations

import base64
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
import re
import tempfile
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from pipeline import (
    compute_image_metrics,
    enhance_lowlight_cctv,
    save_step_by_step_visualization,
)
from video_utils import process_video

ROOT = Path(__file__).resolve().parent
BRAND_LOGO = "data:image/png;base64," + base64.b64encode(
    (ROOT / "assets" / "NoxCitra_logo.png").read_bytes()
).decode("ascii")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULTS = {"target_mean": 0.50, "clahe_clip": 2.0, "sigma_color": 35.0, "sigma_space": 35.0}

st.set_page_config(
    page_title="NoxCitra | Reveal the unseen",
    page_icon="🌘",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "NoxCitra — peningkatan visibilitas citra dan video CCTV berbasis OpenCV."},
)

STYLES = r"""
<style>
:root { --mint:#6CEBD6; --navy:#07101F; --panel:#111D32; --line:#30415B; --muted:#A0B0C9; }
html, body, [data-testid="stApp"], [data-testid="stHeader"] { background-color:#080F1D; }
[data-testid="stApp"] {
  background: radial-gradient(circle at 60% -11%, rgba(68,114,186,.24), transparent 35%),
              radial-gradient(circle at 102% 48%, rgba(74,208,194,.09), transparent 42%), #080F1D;
  color: #ECF4FF;
}
[data-testid="stHeader"] { background:rgba(8,15,29,.85); }
.block-container { max-width:1450px; padding-top:1.75rem; padding-bottom:3rem; }
section[data-testid="stSidebar"] { background:linear-gradient(165deg,#0D192A,#0B1423 62%,#0C1827); border-right:1px solid #253246; }
section[data-testid="stSidebar"] .block-container { padding-top:1.35rem; }
#MainMenu { visibility:hidden; }
h1,h2,h3 { font-family:Inter,ui-sans-serif,system-ui,sans-serif; letter-spacing:-.035em; }
h1 { font-weight:780; }
p,li { line-height:1.62; }
[data-testid="stCaptionContainer"] { color:#8BA0BD; }
[data-testid="stWidgetLabel"] p {font-weight:620; color:#CFDBE9; font-size:.9rem; }
[data-testid="stMarkdownContainer"] a { color:#70EADB; }
[data-testid="stVerticalBlockBorderWrapper"] > div { border-color:#26364A!important; }
[data-testid="stTabs"] button {font-weight:620; color:#A8B8D0; }
button[data-baseweb="tab"][aria-selected="true"] {color:#5AE8D4;}
button[data-baseweb="tab"] {padding-bottom:1rem;}
button[kind="primary"], div.stDownloadButton button[kind="primary"] {
  background:linear-gradient(120deg,#48D9C8,#74EBD9); border:0; color:#082523;
  box-shadow:0 6px 24px rgba(31,207,180,.15); font-weight:780;
}
button[kind="primary"]:hover { background:linear-gradient(120deg,#77EFDF,#A4F7E9); color:#07231F; }
button[kind="secondary"] { border:1px solid #334862; background:rgba(19,36,55,.7); }
[data-testid="stMetric"] {
 background:linear-gradient(145deg,#122237,#0F1A2B); border:1px solid #293B50;
 border-radius:15px; padding:1rem 1.15rem; min-height:118px;
}
[data-testid="stMetricLabel"] { color:#93A9BF; }
[data-testid="stMetricValue"] { color:#F4F9FF; font-weight:750; letter-spacing:-.04em; }
[data-testid="stFileUploader"] { border-radius:14px; }
[data-testid="stImage"] img { border-radius:13px; }
[data-testid="stExpander"] { background:#0F1D30; border-radius:12px; border:1px solid #26374C; }
[data-testid="stProgressBar"] > div > div { background:#5AE8D4; }
[data-testid="stRadio"] > div { gap:.55rem; }
[data-testid="stRadio"] label { border-radius:10px; }
[data-testid="stAlert"] { border-radius:12px; }
.hero-card {display:flex; align-items:center; justify-content:space-between; gap:20px;
  padding:30px 33px 30px; border-radius:24px; border:1px solid #30445F;
  background:linear-gradient(110deg,rgba(19,40,69,.98),rgba(13,26,48,.98) 62%,rgba(13,46,61,.90));
  box-shadow:0 22px 70px rgba(0,0,0,.14); margin:0 0 1.2rem; overflow:hidden; position:relative; }
.hero-card:after {content:""; position:absolute; width:240px;height:240px;right:-75px;top:-110px;
 border-radius:50%;border:40px solid rgba(73,229,205,.055);pointer-events:none;}
.hero-eyebrow {font-size:11px;letter-spacing:.24em;font-weight:800;color:#5AE8D4;margin-bottom:10px;}
.hero-title {font-size:clamp(29px,3.15vw,49px);font-weight:820;color:#F3F9FF;letter-spacing:-.05em;line-height:1.08;margin:0 0 12px;}
.hero-title span { color:#5AE8D4; }
.hero-description {color:#B0C4D8;max-width:630px;font-size:.96rem;line-height:1.6;margin:0;}
.hero-mark {flex:0 0 196px;width:196px;height:196px;position:relative;display:flex;align-items:center;justify-content:center;
  filter:drop-shadow(0 11px 32px rgba(0,220,214,.13));}
.hero-mark img {width:192px;height:192px;object-fit:contain;}
.brand-icon {background:linear-gradient(140deg,#132C49,#0E2B3A);border:1px solid #2B5766;box-shadow:0 5px 18px rgba(23,163,186,.17);overflow:hidden;}
.brand-icon img {width:100%;height:100%;object-fit:contain;}
.hero-title small {display:block;font-weight:760;font-size:clamp(19px,1.8vw,25px);margin-bottom:9px;color:#86A9CC;letter-spacing:-.03em;}
.hero-title span {color:#76EFDC;}
.brand-caption {font-size:.67rem;letter-spacing:.15em;font-weight:700;color:#6ABAC0;}

.brand {display:flex;align-items:center;gap:12px;padding:8px 0 17px;}
.brand-icon {height:54px;width:54px;border-radius:14px;background:linear-gradient(145deg,#4FDCCB,#3C78B8);
 display:grid;place-items:center; color:#092434;font-size:24px;font-weight:900;box-shadow:0 6px 18px rgba(40,187,184,.2);}
.brand-name {font-size:23px;font-weight:820;letter-spacing:-.04em;color:#F2F7FF;line-height:1.1;}
.brand-sub {font-size:10px;letter-spacing:.16em;color:#8CA8BC;margin-top:5px;font-weight:700;}
.side-kicker {font-size:11px;letter-spacing:.18em;color:#6F8AA7;font-weight:800;margin:12px 0 7px;}
.sidebar-hint {background:#13253A;border:1px solid #294356;border-radius:12px;padding:13px 15px;color:#A9BFD0;font-size:.84rem;line-height:1.5;margin-top:12px;}
.sidebar-hint b {color:#D4FAF4;}
.section-top {display:flex;align-items:flex-end;justify-content:space-between;gap:1rem;margin:1.3rem 0 .75rem;}
.section-title {font-size:1.34rem;font-weight:760;letter-spacing:-.03em;color:#ECF4FF;margin:0 0 5px;}
.section-desc {font-size:.91rem;color:#8FA4BA;margin:0;}
.micro-tag {font-size:.71rem;letter-spacing:.08em;font-weight:780;display:inline-flex;align-items:center;
 border:1px solid #295753;color:#75E6D9;border-radius:99px;padding:6px 12px;white-space:nowrap;background:#113335;}
.info-strip {display:flex;gap:11px;flex-wrap:wrap;margin:0 0 15px;}
.info-pill {font-size:.76rem;color:#B3C5D8;background:#121F32;border:1px solid #25394E;padding:7px 11px;border-radius:9px;}
.info-pill strong {color:#E3F8F5;}
.callout {border-radius:12px;border:1px solid #29485A;background:#102B36;padding:13px 16px;
 color:#BFE4E4;font-size:.86rem;line-height:1.6;margin:.55rem 0 1rem;}
.callout-muted {background:#102035;border-color:#283B52;color:#AEBFD2;}
.stage-caption {color:#A8BDD2;font-size:.83rem;padding:6px 0 2px;font-weight:630;}
.stage-head {font-size:.78rem;letter-spacing:.07em;text-transform:uppercase;color:#87BFC6;font-weight:800;margin:8px 0 7px;}
.empty-state {background:linear-gradient(120deg,#122138,#102536);padding:28px 28px;border:1px dashed #33586A;
 border-radius:16px;display:flex;align-items:center;justify-content:center;gap:13px;color:#C3D9E3;}
.empty-state strong {color:#F0F7FF;}
.footer {padding-top:15px;text-align:center;font-size:.78rem;color:#67809A;}
hr {border-color:#29384B!important;}
@media(max-width:900px){.hero-card{padding:24px 22px}.hero-mark{display:none}.block-container{padding-top:1rem}}
</style>
"""
st.markdown(STYLES, unsafe_allow_html=True)


def page_heading(title: str, description: str, badge: str = "") -> None:
    badge_html = f'<span class="micro-tag">{escape(badge)}</span>' if badge else ""
    st.markdown(
        f'<div class="section-top"><div><div class="section-title">{escape(title)}</div>'
        f'<p class="section-desc">{escape(description)}</p></div>{badge_html}</div>',
        unsafe_allow_html=True,
    )


def decode_image(raw: bytes) -> np.ndarray:
    array = np.frombuffer(raw, dtype=np.uint8)
    if array.size == 0:
        raise ValueError("File gambar kosong.")
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None or min(image.shape[:2]) < 3:
        raise ValueError("Gambar tidak valid atau terlalu kecil. Gunakan PNG atau JPG.")
    return image


def available_samples() -> dict[str, tuple[Path, Path | None]]:
    choices: dict[str, tuple[Path, Path | None]] = {}
    for base, name in [
        (ROOT / "samples/eval15", "LOL eval15 · Ground truth"),
        (ROOT / "LOLdataset/eval15", "LOL tambahan · Ground truth"),
        (ROOT / "eval15", "Dataset lokal · Ground truth"),
    ]:
        low, high = base / "low", base / "high"
        if low.is_dir():
            for path in sorted(low.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                    ref = high / path.name
                    choices[f"{name} / {path.name}"] = (path, ref if ref.exists() else None)
    for base, name in [(ROOT / "samples/test", "Test · Tanpa ground truth"), (ROOT / "Test", "Test lokal")]:
        if base.is_dir():
            for path in sorted(base.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                    choices[f"{name} / {path.relative_to(base)}"] = (path, None)
    return choices


def safe_filename(filename: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", Path(filename).stem)[:60] or "gambar"


def _to_data_url(rgb: np.ndarray, max_side: int = 1250) -> str:
    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        factor = max_side / max(h, w)
        rgb = cv2.resize(rgb, (max(2, int(w * factor)), max(2, int(h * factor))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        raise ValueError("Gagal menyiapkan pratinjau gambar.")
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def interactive_comparison(original_rgb: np.ndarray, enhanced_rgb: np.ndarray) -> None:
    """Accessible before/after image slider in a sandboxed Streamlit component."""
    before, after = _to_data_url(original_rgb), _to_data_url(enhanced_rgb)
    h, w = original_rgb.shape[:2]
    # Reasonable aspect ratio in iframe; preserve full image (no crop).
    ratio = w / max(h, 1)
    view_height = int(min(560, max(230, 970 / max(ratio, 0.55))))
    view_height = max(230, view_height)
    content = f"""<!doctype html><html lang="id"><meta charset="utf-8"/>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:transparent;color:#EAF3FC;font-family:system-ui,-apple-system,sans-serif}}
.frame{{border:1px solid #2C4660;border-radius:17px;overflow:hidden;position:relative;height:{view_height}px;
background:#111D2C;user-select:none;-webkit-user-select:none}}
.frame img{{height:100%;width:100%;position:absolute;inset:0;object-fit:contain;pointer-events:none}}
.img-before{{clip-path:inset(0 50% 0 0)}}
.label{{position:absolute;top:15px;padding:7px 12px;border-radius:9px;font-size:11px;letter-spacing:.07em;font-weight:800;
background:rgba(9,20,31,.83);backdrop-filter:blur(5px);border:1px solid #385166;z-index:2}}
.label-before{{left:15px}}.label-after{{right:15px;color:#70ECDA}}
.divider{{position:absolute;left:50%;top:0;bottom:0;width:2px;background:#F2FAFE;z-index:4;pointer-events:none}}
.knob{{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);height:44px;width:44px;border-radius:50%;
background:#E6FFFA;color:#143B41;font-size:20px;font-weight:900;display:grid;place-items:center;box-shadow:0 4px 18px #0008}}
.range{{position:absolute;inset:0;width:100%;height:100%;opacity:0;z-index:8;cursor:ew-resize;margin:0}}
.note{{font-size:12px;color:#9EB4C9;text-align:center;padding:10px 0 0}}
</style>
<div class="frame"><img alt="Hasil enhancement" src="{after}"/><img id="before" class="img-before" alt="Citra sebelum enhancement" src="{before}"/>
<div class="label label-before">SEBELUM</div><div class="label label-after">SESUDAH</div>
<div id="line" class="divider"><div class="knob">↔</div></div>
<input class="range" id="range" aria-label="Geser untuk membandingkan citra sebelum dan sesudah" type="range" min="0" max="100" value="50"/>
</div><div class="note">← Geser garis untuk membandingkan hasil · Bisa dipakai dengan mouse atau sentuhan →</div>
<script>const slider=document.getElementById('range'),before=document.getElementById('before'),line=document.getElementById('line');
slider.addEventListener('input',()=>{{before.style.clipPath=`inset(0 ${{100-slider.value}}% 0 0)`;line.style.left=slider.value+'%'}});</script>
</html>"""
    components.html(content, height=view_height + 43, scrolling=False)


def histograms_figure(results: dict) -> plt.Figure:
    hist_items = [
        ("01 · Input", results["l_original"], "#7893AA"),
        ("02 · Gamma", results["l_gamma"], "#58B5F2"),
        ("03 · CLAHE", results["l_clahe"], "#AB96FF"),
        ("04 · Bilateral", results["l_final"], "#5AE8D4"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 3.4), dpi=125)
    fig.patch.set_facecolor("#101D30")
    for ax, (title, channel, color) in zip(axes, hist_items):
        values = np.bincount(channel.ravel(), minlength=256)
        ax.set_facecolor("#101D30")
        ax.fill_between(range(256), values, color=color, alpha=.22)
        ax.plot(range(256), values, color=color, lw=1.25)
        ax.set_xlim(0, 255)
        ax.set_title(title, color="#E8F4FC", fontsize=11, loc="left", pad=15, weight="bold")
        ax.set_xlabel("Intensitas kanal L", fontsize=8, color="#9CB0C2")
        ax.tick_params(colors="#91A3B8", labelsize=8, length=0)
        for side in ax.spines.values():
            side.set_color("#2A3A4F")
        ax.grid(axis="y", alpha=.13, color="white")
    axes[0].set_ylabel("Jumlah piksel", color="#9CB0C2", fontsize=9)
    fig.tight_layout(pad=2)
    return fig


def image_mode(params: dict) -> None:
    page_heading("Image enhancement", "Uji gambar CCTV gelap, bandingkan hasil, dan lihat prosesnya secara transparan.", "IMAGE WORKSPACE")
    source = st.radio("Sumber gambar", ["Dataset sampel", "Upload gambar"], horizontal=True, key="image_source")
    original_bytes: bytes | None = None
    reference_bytes: bytes | None = None
    source_name = "gambar.png"
    if source == "Dataset sampel":
        samples = available_samples()
        if not samples:
            st.warning("Belum ada sampel. Tambahkan citra ke folder samples/eval15/low dan high.")
            return
        pick = st.selectbox("Pilih gambar untuk dianalisis", list(samples), key="sample_pick")
        sample_path, ref_path = samples[pick]
        original_bytes, source_name = sample_path.read_bytes(), sample_path.name
        reference_bytes = ref_path.read_bytes() if ref_path is not None else None
        st.markdown(
            '<div class="info-strip"><span class="info-pill">✦ Sampel siap diproses</span>'
            f'<span class="info-pill">{ "Referensi tersedia untuk evaluasi PSNR / SSIM" if ref_path else "Tanpa referensi (PSNR / SSIM tidak dihitung)" }</span></div>',
            unsafe_allow_html=True,
        )
    else:
        ca, cb = st.columns([1, 1], gap="large")
        with ca:
            uploaded = st.file_uploader("Unggah citra low-light", type=["jpg", "jpeg", "png"], key="img_file")
        with cb:
            ref_uploaded = st.file_uploader("Gambar referensi normal (opsional)", type=["jpg", "jpeg", "png"], key="ref_file",
                                            help="Pastikan dimensi gambar referensi sama dengan gambar input.")
        if uploaded is not None:
            original_bytes, source_name = uploaded.getvalue(), uploaded.name
        if ref_uploaded is not None:
            reference_bytes = ref_uploaded.getvalue()
    if original_bytes is None:
        st.markdown('<div class="empty-state"><div>✦</div><div><strong>Belum ada gambar.</strong><br/>Upload gambar CCTV minim cahaya untuk memulai analisis.</div></div>', unsafe_allow_html=True)
        return
    if len(original_bytes) > 20 * 1024 * 1024:
        st.error("Gambar lebih dari 20 MB. Gunakan file yang lebih kecil agar server tetap stabil.")
        return
    try:
        original = decode_image(original_bytes)
        reference = decode_image(reference_bytes) if reference_bytes is not None else None
    except (ValueError, cv2.error) as exc:
        st.error(f"Tidak bisa membuka gambar: {exc}")
        return
    if original.shape[0] * original.shape[1] > 12_000_000:
        st.error("Resolusi gambar melebihi 12 megapiksel. Kecilkan gambar sebelum diproses.")
        return
    if reference is not None and reference.shape != original.shape:
        st.warning("Ukuran gambar referensi berbeda dengan input. Referensi diabaikan agar PSNR/SSIM valid.")
        reference = None

    try:
        with st.spinner("Meningkatkan visibilitas gambar..."):
            start = time.perf_counter()
            results = enhance_lowlight_cctv(original, **params)
            duration_ms = (time.perf_counter() - start) * 1000
            metrics_before = compute_image_metrics(original, reference)
            metrics_after = compute_image_metrics(results["final_bgr"], reference)
    except (ValueError, cv2.error) as exc:
        st.error(f"Pemrosesan gagal: {exc}")
        return

    h, w = original.shape[:2]
    st.markdown(
        f'<div class="info-strip"><span class="info-pill"><strong>FILE</strong> · {escape(source_name)}</span>'
        f'<span class="info-pill"><strong>RESOLUSI</strong> · {w} × {h}</span>'
        f'<span class="info-pill"><strong>PIPELINE</strong> · Gamma → CLAHE → Bilateral</span></div>',
        unsafe_allow_html=True,
    )
    tab_preview, tab_steps, tab_metrics = st.tabs(["◉  Hasil & perbandingan", "▦  Tahapan & histogram", "▤  Evaluasi kualitas"])
    with tab_preview:
        page_heading("Before / After", "Tarik garis pada gambar untuk melihat perubahan detail setelah enhancement.")
        view = st.radio("Mode tampilan", ["Slider interaktif", "Berdampingan"], horizontal=True, key="compare_view")
        if view == "Slider interaktif":
            interactive_comparison(results["original_rgb"], results["final_rgb"])
        else:
            left, right = st.columns(2, gap="medium")
            with left:
                st.markdown('<div class="stage-head">BEFORE · ORIGINAL</div>', unsafe_allow_html=True)
                st.image(results["original_rgb"], use_container_width=True)
            with right:
                st.markdown('<div class="stage-head">AFTER · ENHANCED</div>', unsafe_allow_html=True)
                st.image(results["final_rgb"], use_container_width=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Waktu pipeline", f"{duration_ms:.1f} ms")
        c2.metric("Gamma adaptif", f"{results['gamma_value']:.4f}")
        c3.metric("Luminansi awal", f"{results['mean_luminance']:.4f}")
        c4.metric("Entropi hasil (IE)", f"{metrics_after['IE']:.4f}")
        st.markdown('<div class="stage-caption">Hasil gambar akan disimpan sebagai PNG tanpa mengubah resolusi aslinya.</div>', unsafe_allow_html=True)
        ok, encoded = cv2.imencode(".png", results["final_bgr"])
        if ok:
            st.download_button("↓  Unduh gambar hasil", encoded.tobytes(), file_name=f"{safe_filename(source_name)}_NoxCitra.png",
                               mime="image/png", type="primary", key="save_image")

    with tab_steps:
        page_heading("Di balik setiap piksel", "Setiap proses dapat diperiksa, bukan hanya hasil akhirnya.", "TRANSPARENT PIPELINE")
        stages = [
            ("01 · Input asli", "Citra sebelum pemrosesan", results["original_rgb"]),
            ("02 · Adaptive Gamma", "Penerangan otomatis pada kanal L", results["rgb_after_gamma"]),
            ("03 · CLAHE", "Penguatan kontras lokal", results["rgb_after_clahe"]),
            ("04 · Bilateral Filter", "Peredaman noise sambil menjaga tepi", results["final_rgb"]),
        ]
        grid = st.columns(4, gap="medium")
        for col, (stage, description, frame) in zip(grid, stages):
            with col:
                st.markdown(f'<div class="stage-head">{escape(stage)}</div>', unsafe_allow_html=True)
                st.image(frame, use_container_width=True)
                st.markdown(f'<div class="stage-caption">{escape(description)}</div>', unsafe_allow_html=True)
        page_heading("Histogram luminansi", "Distribusi intensitas kanal L dari gelap (0) hingga terang (255).")
        fig = histograms_figure(results)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        with tempfile.TemporaryDirectory(prefix="noxcitra_") as tmp:
            path = Path(tmp) / "visualisasi.png"
            save_step_by_step_visualization(results, str(path))
            png_bytes = path.read_bytes()
        st.download_button("↓  Unduh pipeline & histogram (300 DPI)", png_bytes,
                           file_name=f"{safe_filename(source_name)}_NoxCitra_pipeline.png", mime="image/png", key="save_pipeline")

    with tab_metrics:
        page_heading("Evaluasi citra", "Perbandingan numerik sebelum dan sesudah enhancement.", "QUALITY INSIGHTS")
        c1, c2, c3 = st.columns(3)
        for col, (key, label) in zip([c1, c2, c3], [("SD", "Deviasi standar (SD)"), ("IE", "Information entropy (IE)"), ("AG", "Average gradient (AG)")]):
            col.metric(label, f"{metrics_after[key]:.4f}", f"{metrics_after[key] - metrics_before[key]:+.4f}", delta_color="off")
            col.caption(f"Nilai gambar asli: {metrics_before[key]:.4f}")
        st.markdown('<div class="callout callout-muted">SD, IE, dan AG menggambarkan karakteristik citra, tetapi naiknya angka tidak selalu berarti kualitas visual atau keaslian detail meningkat.</div>', unsafe_allow_html=True)
        if reference is not None:
            page_heading("Terhadap ground truth", "PSNR dan SSIM menggunakan gambar normal dengan ukuran yang sama.")
            p1, p2 = st.columns([1, 2], gap="medium")
            with p1:
                st.image(cv2.cvtColor(reference, cv2.COLOR_BGR2RGB), caption="Referensi normal / ground truth", use_container_width=True)
            with p2:
                m1, m2 = st.columns(2)
                m1.metric("PSNR hasil", f"{metrics_after['PSNR']:.4f} dB", f"{metrics_after['PSNR']-metrics_before['PSNR']:+.4f} dB", delta_color="off")
                m2.metric("SSIM hasil", f"{metrics_after['SSIM']:.4f}", f"{metrics_after['SSIM']-metrics_before['SSIM']:+.4f}", delta_color="off")
                st.caption(f"Sebelum enhancement: PSNR {metrics_before['PSNR']:.4f} dB · SSIM {metrics_before['SSIM']:.4f}")
        else:
            st.info("PSNR dan SSIM hanya dihitung jika tersedia pasangan gambar referensi dengan dimensi sama.")


def video_mode(params: dict) -> None:
    page_heading("Video enhancement", "Proses rekaman CCTV frame demi frame dengan pipeline yang sama.", "VIDEO WORKSPACE")
    uploaded = st.file_uploader("Unggah rekaman CCTV (MP4 / AVI)", type=["mp4", "avi"], key="video_file")
    st.caption("Mode hosting: video maksimal 40 MB, maksimal 600 frame, dan resolusi output maksimal 1280 × 720 agar lebih stabil di server gratis.")
    max_frames = st.select_slider(
        "Maksimum frame untuk diproses",
        options=[60, 120, 300, 600], value=300, key="video_limit",
        help="Untuk video dengan jumlah frame lebih kecil dari batas, semua frame akan diproses.",
    )
    if uploaded is None:
        st.markdown('<div class="empty-state">🎞️ &nbsp;<div><strong>Rekaman siap dianalisis?</strong><br/>Unggah video MP4/AVI. Untuk demo, gunakan klip 5–15 detik terlebih dahulu.</div></div>', unsafe_allow_html=True)
        st.markdown('<div class="callout callout-muted">Video diproses frame-by-frame. Suara asli tidak disalin ke video hasil. Kecepatan tergantung resolusi dan kapasitas server. Unggahan diproses pada server dan disimpan sementara selama proses berlangsung; hindari rekaman sensitif pada aplikasi publik.</div>', unsafe_allow_html=True)
        return
    if uploaded.size > 40 * 1024 * 1024:
        st.error("Ukuran video melebihi 40 MB. Gunakan rekaman lebih pendek atau kompres file untuk demo.")
        return
    content = uploaded.getvalue()
    signature = sha256(content).hexdigest() + repr((max_frames, tuple(sorted(params.items()))))
    st.markdown('<div class="callout callout-muted">Tip: gunakan klip 5–15 detik. Untuk rekaman panjang atau resolusi tinggi, kerjakan secara lokal agar tidak melewati batas server gratis.</div>', unsafe_allow_html=True)
    if st.button("▶  Proses rekaman", type="primary", key="run_video"):
        progress = st.progress(0.0, text="Menyiapkan rekaman...")
        frame_count = st.empty()

        def report(done: int, total: int) -> None:
            if total > 0:
                progress.progress(min(1.0, done / total), text=f"Enhancing frame {done} dari {total}")
            frame_count.caption(f"Frame selesai: {done}")

        try:
            result = process_video(content, source_extension=Path(uploaded.name).suffix, max_frames=max_frames,
                                   max_output_size=(1280, 720), progress_callback=report, **params)
        except (ValueError, RuntimeError, cv2.error, OSError) as exc:
            st.error(f"Gagal mengolah video: {exc}")
            return
        progress.progress(1.0, text="Video selesai diproses")
        frame_count.empty()
        st.session_state["noxcitra_video"] = result
        st.session_state["noxcitra_signature"] = signature
    if st.session_state.get("noxcitra_signature") != signature:
        st.caption("Klik **Proses rekaman** untuk membuat hasil dengan pengaturan saat ini.")
        return
    result = st.session_state["noxcitra_video"]
    st.success(f"Selesai memproses {result.total_frames} frame.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Frame diproses", f"{result.total_frames}")
    k2.metric("Waktu per frame", f"{result.average_ms:.2f} ms")
    k3.metric("Kecepatan pipeline", f"{result.processing_fps:.1f} FPS")
    k4.metric("FPS video sumber", f"{result.source_fps:.1f}")
    st.caption(f"Resolusi sumber: {result.input_size[0]} × {result.input_size[1]} · Resolusi hasil: {result.output_size[0]} × {result.output_size[1]} · Ukuran hasil: {result.output_megabytes:.2f} MB. FPS pipeline tidak termasuk encoding, decoding, dan penayangan.")
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="stage-head">BEFORE · REKAMAN ASLI</div>', unsafe_allow_html=True)
        if Path(uploaded.name).suffix.lower() == ".mp4":
            st.video(content, format="video/mp4")
        else:
            st.info("Pratinjau AVI mungkin tidak didukung browser, tetapi tetap diproses.")
    with right:
        st.markdown('<div class="stage-head">AFTER · HASIL PENGOLAHAN</div>', unsafe_allow_html=True)
        if result.browser_playable:
            st.video(result.video_bytes, format=result.mimetype)
        else:
            st.warning("Pratinjau belum tersedia karena codec H.264 tidak berhasil dibuat. File tetap dapat diunduh.")
    st.download_button("↓  Unduh video hasil", result.video_bytes, file_name=f"{safe_filename(uploaded.name)}_NoxCitra{result.extension}",
                       mime=result.mimetype, type="primary", key="save_video")


with st.sidebar:
    st.markdown(
        f'<div class="brand"><div class="brand-icon"><img src="{BRAND_LOGO}" alt="Logo NoxCitra" /></div>'
        '<div><div class="brand-name">NoxCitra</div>'
        '<div class="brand-sub">LOW-LIGHT VISION STUDIO</div></div></div>', unsafe_allow_html=True,
    )
    st.markdown('<div class="side-kicker">WORKSPACE</div>', unsafe_allow_html=True)
    mode = st.radio("Mode analisis", ["◫  Analisis gambar", "▣  Analisis video"], key="work_mode", label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="side-kicker">IMAGE PROCESSING</div>', unsafe_allow_html=True)
    custom = st.toggle("Aktifkan parameter kustom", value=False, key="custom_params",
                       help="Secara default menggunakan parameter yang divalidasi pada 15 pasangan LOL eval15.")
    if custom:
        st.caption("Mode eksperimen · perubahan parameter dapat mengubah hasil metrik")
    else:
        st.caption("Mode standar · parameter hasil kalibrasi")
    target_mean = st.slider("Target luminansi", 0.30, 0.70, DEFAULTS["target_mean"], .01,
                            disabled=not custom, key="target_luminance")
    clahe_clip = st.slider("CLAHE clip limit", 1.0, 5.0, DEFAULTS["clahe_clip"], .1,
                           disabled=not custom, key="clahe_clip")
    sigma_color = st.slider("Bilateral · sigma color", 10.0, 100.0, DEFAULTS["sigma_color"], 1.0,
                            disabled=not custom, key="sigma_color")
    sigma_space = st.slider("Bilateral · sigma space", 10.0, 100.0, DEFAULTS["sigma_space"], 1.0,
                            disabled=not custom, key="sigma_space")
    if not custom:
        target_mean, clahe_clip, sigma_color, sigma_space = DEFAULTS.values()
    st.markdown('<div class="sidebar-hint"><b>Pipeline standar</b><br/>01 · Adaptive Gamma<br/>02 · CLAHE (CIE LAB)<br/>03 · Bilateral Filter<br/><br/>Kanal A/B warna tetap dipertahankan.</div>', unsafe_allow_html=True)
    with st.expander("Cara kerja algoritma"):
        st.markdown("**CIE LAB** memisahkan luminansi L dari warna. **Adaptive Gamma** mengangkat pencahayaan, **CLAHE** meningkatkan kontras lokal, dan **Bilateral Filter** membantu meredam noise tanpa menghapus garis tepi secara agresif.")

params = {"target_mean": target_mean, "clahe_clip": clahe_clip, "sigma_color": sigma_color, "sigma_space": sigma_space}
st.markdown(
    '<div class="hero-card"><div><div class="hero-eyebrow">NOXCITRA  ·  LOW-LIGHT IMAGE ENHANCEMENT</div>'
    '<h1 class="hero-title"><small>Reveal the unseen.</small>Lihat lebih jelas. <span>Bahkan dalam gelap.</span></h1>'
    '<p class="hero-description">NoxCitra meningkatkan visibilitas gambar dan video CCTV minim cahaya. '
    'Bandingkan sebelum–sesudah, telusuri setiap tahap OpenCV, dan evaluasi kualitas citra melalui satu workspace.</p>'
    f'</div><div class="hero-mark"><img src="{BRAND_LOGO}" alt="Ikon NoxCitra" /></div></div>', unsafe_allow_html=True,
)
st.markdown(
    '<div class="info-strip"><span class="info-pill">✦ <strong>3 tahap enhancement</strong></span>'
    '<span class="info-pill">◎ <strong>15 pasangan LOL eval15</strong></span>'
    '<span class="info-pill">◫ <strong>Gambar & video</strong></span>'
    '<span class="info-pill">▧ <strong>OpenCV · LAB</strong></span></div>', unsafe_allow_html=True,
)
if mode.startswith("◫"):
    image_mode(params)
else:
    video_mode(params)
st.markdown('<div class="footer">NoxCitra · Reveal the unseen · Image enhancement berbasis OpenCV · Hasil bergantung pada kondisi sumber cahaya dan kualitas rekaman.</div>', unsafe_allow_html=True)
