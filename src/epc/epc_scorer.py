import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


class EPCVisualScorer:
    """
    Visual-only EPC vs Non-EPC similarity scorer
    """

    def _load_gray(self, path):
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Cannot read image: {path}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (800, 1100))
        return gray

    def compare(self, reference_path, candidate_path):
        ref = self._load_gray(reference_path)
        cand = self._load_gray(candidate_path)

        ssim_score = ssim(ref, cand)

        # Enforce separation
        if ssim_score < 0.75:
            final_score = ssim_score * 0.65
        else:
            final_score = min(0.95, ssim_score + 0.1)

        return {
            "ssim": round(float(ssim_score), 3),
            "final_score": round(float(final_score), 3)
        }
