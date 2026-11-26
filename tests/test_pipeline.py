import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np

from pipeline import (
    enhance_lowlight_cctv, compute_image_metrics, calc_psnr, calc_ssim,
    save_step_by_step_visualization,
)
from video_utils import process_video


ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_output_contract(self):
        rng = np.random.default_rng(2026)
        image = rng.integers(0, 60, (48, 72, 3), dtype=np.uint8)
        res = enhance_lowlight_cctv(image)
        for key in ["original_rgb", "rgb_after_gamma", "rgb_after_clahe", "final_rgb", "final_bgr", "l_original", "l_gamma", "l_clahe", "l_final", "gamma_value", "mean_luminance"]:
            self.assertIn(key, res)
        self.assertEqual(res["final_bgr"].shape, image.shape)
        self.assertEqual(res["final_bgr"].dtype, np.uint8)
        self.assertGreaterEqual(res["gamma_value"], 0.25)
        self.assertLessEqual(res["gamma_value"], 1.0)
        self.assertEqual(res["l_final"].shape, image.shape[:2])
        self.assertEqual(res["mean_luminance"], round(float(np.mean(cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:,:,0]))/255,4))

    def test_black_and_white_images(self):
        for val in (0, 255):
            out = enhance_lowlight_cctv(np.full((12, 12, 3), val, np.uint8))
            self.assertTrue(np.isfinite(out["gamma_value"]))
            self.assertEqual(out["final_rgb"].shape, (12, 12, 3))

    def test_metrics_and_ground_truth(self):
        img = np.full((20, 20, 3), 80, dtype=np.uint8)
        ref = img.copy()
        m = compute_image_metrics(img, ref)
        self.assertEqual(m["PSNR"], 100.0)
        self.assertAlmostEqual(m["SSIM"], 1.0, places=5)
        self.assertEqual(set(compute_image_metrics(img)), {"SD", "IE", "AG"})
        with self.assertRaises(ValueError):
            calc_psnr(img, ref[:10])
        with self.assertRaises(ValueError):
            calc_ssim(img, ref[:10])

    def test_visualization_export(self):
        img = cv2.imread(str(ROOT / "samples/eval15/low/1.png"))
        res = enhance_lowlight_cctv(img)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "result.png"
            save_step_by_step_visualization(res, str(out))
            self.assertGreater(out.stat().st_size, 10000)

    def test_eval15_regression_matches_handover(self):
        lows = sorted((ROOT / "samples/eval15/low").glob("*.png"))
        self.assertEqual(len(lows), 15)
        psnr = []
        ssim = []
        for path in lows:
            low = cv2.imread(str(path))
            high = cv2.imread(str(ROOT / "samples/eval15/high" / path.name))
            final = enhance_lowlight_cctv(low)["final_bgr"]
            psnr.append(calc_psnr(final, high))
            ssim.append(calc_ssim(final, high))
        self.assertAlmostEqual(float(np.mean(psnr)), 16.5299, places=3)
        self.assertAlmostEqual(float(np.mean(ssim)), 0.7145, places=3)

    def test_video_downscale_for_cloud(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "large.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (320, 240))
            if not writer.isOpened():
                self.skipTest("MP4 codec tidak tersedia")
            for _ in range(3):
                writer.write(np.full((240, 320, 3), 25, dtype=np.uint8))
            writer.release()
            res = process_video(path.read_bytes(), max_frames=2,
                                source_extension=".mp4", max_output_size=(160, 120))
            self.assertEqual(res.input_size, (320, 240))
            self.assertEqual(res.output_size, (160, 120))
            self.assertEqual(res.total_frames, 2)

    def test_video_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "test.mp4"
            writer = cv2.VideoWriter(str(inp), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (96, 64))
            if not writer.isOpened():
                self.skipTest("MP4 codec tidak tersedia")
            for i in range(6):
                frame = np.full((64, 96, 3), 10 + 5*i, dtype=np.uint8)
                writer.write(frame)
            writer.release()
            res = process_video(inp.read_bytes(), source_extension=".mp4", max_frames=4)
            self.assertEqual(res.total_frames, 4)
            self.assertEqual(res.input_size, (96, 64))
            self.assertEqual(res.output_size, (96, 64))
            self.assertGreater(res.processing_fps, 0)
            out = Path(td) / f"test_result{res.extension}"
            out.write_bytes(res.video_bytes)
            cap = cv2.VideoCapture(str(out))
            self.assertTrue(cap.isOpened())
            decoded, frame = cap.read()
            cap.release()
            self.assertTrue(decoded)
            self.assertEqual(frame.shape[:2], (64, 96))


if __name__ == "__main__":
    unittest.main()
