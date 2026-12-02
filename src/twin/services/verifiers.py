"""Pluggable Image Verifiers for Minecraft Textures (Phase 3).

Provides:
- BaseVerifier: Abstract contract for verification stages.
- DiffMaskVerifier: Ultra-fast (0.12ms) union-mask and RGB tolerance verifier.
- SSIMVerifier: Structural similarity verifier for backward-compatibility.
- get_verifier: Factory resolver based on runtime config.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from twin.core.config import settings
from twin.services.classifier import inspect_texture
from twin.services.converter import single2double
from twin.services.hasher import compute_ssim
from twin.utils.image import load_image


@dataclass(frozen=True, slots=True)
class PreparedDiffTexture:
    """Cached pre-converted RGB uint8 buffer and alpha validity mask."""

    width: int
    height: int
    rgb: np.ndarray
    mask: np.ndarray


@dataclass
class VerifyResult:
    """Unified outcome returned by any Verifier implementation."""

    passed: bool
    score: float  # Normalized similarity score [0.0, 1.0], higher = more similar
    diff_ratio: float = 0.0  # Fraction of differing pixels [0.0, 1.0]
    details: dict = field(default_factory=dict)


class BaseVerifier(ABC):
    """Abstract base class defining the texture verification interface."""

    @abstractmethod
    def verify(self, query_img: Image.Image, cand_img: Image.Image) -> VerifyResult:
        """Verify similarity between two in-memory PIL images."""
        ...

    def verify_path(self, query_img: Image.Image, cand_path: str) -> VerifyResult:
        """Helper to load candidate image from disk and verify against query."""
        if not cand_path or not Path(cand_path).exists():
            return VerifyResult(passed=False, score=0.0, diff_ratio=1.0)
        cand_img = load_image(cand_path)
        if cand_img is None:
            return VerifyResult(passed=False, score=0.0, diff_ratio=1.0)
        return self.verify(query_img, cand_img)


class DiffMaskVerifier(BaseVerifier):
    """Adaptive Union-Mask Differencing Verifier.

    Adapted from Eidolon's verifier.rs.
    Computes an alpha union-mask ((Alpha_A > 10) | (Alpha_B > 10)),
    evaluates per-pixel RGB delta against a tolerance threshold,
    and calculates diff_ratio = differing_pixels / valid_mask_pixels.

    Executes in ~0.10ms on 64x64 textures via vectorized NumPy operations.
    """

    def __init__(
        self,
        tolerance: int | None = None,
        threshold: float | None = None,
        alpha_threshold: int | None = None,
    ) -> None:
        self.tolerance = (
            tolerance if tolerance is not None else settings.diffmask_tolerance
        )
        self.threshold = (
            threshold if threshold is not None else settings.diffmask_diff_ratio_threshold
        )
        self.alpha_threshold = (
            alpha_threshold if alpha_threshold is not None else settings.diffmask_alpha_threshold
        )

    def prepare(self, img: Image.Image) -> PreparedDiffTexture:
        """Upgrade legacy 64x32 skins, normalize to contiguous RGB uint8, and cache alpha mask."""
        rep = inspect_texture(img)
        working = single2double(img) if rep.can_auto_upgrade else img
        rgba_img = working.convert("RGBA") if working.mode != "RGBA" else working
        try:
            arr = np.asarray(rgba_img, dtype=np.uint8)
            rgb = np.ascontiguousarray(arr[:, :, :3])
            mask = np.ascontiguousarray(arr[:, :, 3] > self.alpha_threshold)
            return PreparedDiffTexture(
                width=rgba_img.width,
                height=rgba_img.height,
                rgb=rgb,
                mask=mask,
            )
        finally:
            if rgba_img is not working:
                rgba_img.close()
            if working is not img:
                working.close()

    @staticmethod
    def _upscale_nearest(
        rgb: np.ndarray, mask: np.ndarray, target_w: int, target_h: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Upscale RGB + boolean alpha mask using nearest-neighbor sampling."""
        h, w = rgb.shape[:2]
        if (w, h) == (target_w, target_h):
            return rgb, mask
        if target_w % w == 0 and target_h % h == 0:
            kx = target_w // w
            ky = target_h // h
            return (
                np.repeat(np.repeat(rgb, ky, axis=0), kx, axis=1),
                np.repeat(np.repeat(mask, ky, axis=0), kx, axis=1),
            )
        rgb_img = Image.fromarray(rgb, mode="RGB").resize(
            (target_w, target_h), resample=Image.Resampling.NEAREST
        )
        mask_img = Image.fromarray(mask.astype(np.uint8), mode="L").resize(
            (target_w, target_h), resample=Image.Resampling.NEAREST
        )
        try:
            return np.asarray(rgb_img, dtype=np.uint8), np.asarray(mask_img, dtype=np.uint8) > 0
        finally:
            rgb_img.close()
            mask_img.close()

    def _rgb_bounds(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute inclusive uint8 [lo, hi] bounds for exact ``|c - q| > tolerance`` checks."""
        q_i16 = rgb.astype(np.int16)
        lo = np.clip(q_i16 - self.tolerance, 0, 255).astype(np.uint8)
        hi = np.clip(q_i16 + self.tolerance, 0, 255).astype(np.uint8)
        return lo, hi

    def _build_result(self, diff_pixels: int, total_valid: int) -> VerifyResult:
        if total_valid == 0:
            return VerifyResult(passed=True, score=1.0, diff_ratio=0.0)
        diff_ratio = diff_pixels / total_valid
        passed = diff_ratio <= self.threshold
        score = round(max(0.0, 1.0 - diff_ratio), 4)
        return VerifyResult(
            passed=passed,
            score=score,
            diff_ratio=round(diff_ratio, 4),
            details={
                "diff_pixels": diff_pixels,
                "total_valid": total_valid,
                "tolerance": self.tolerance,
            },
        )

    def verify_prepared(
        self, q: PreparedDiffTexture, c: PreparedDiffTexture
    ) -> VerifyResult:
        """Verify two pre-prepared textures without redundant PIL conversions."""
        rgb1, mask1 = q.rgb, q.mask
        rgb2, mask2 = c.rgb, c.mask

        if (q.width, q.height) != (c.width, c.height):
            if q.width * c.height == q.height * c.width:
                target_w = max(q.width, c.width)
                target_h = max(q.height, c.height)
                rgb1, mask1 = self._upscale_nearest(rgb1, mask1, target_w, target_h)
                rgb2, mask2 = self._upscale_nearest(rgb2, mask2, target_w, target_h)
            else:
                return VerifyResult(
                    passed=False,
                    score=0.0,
                    diff_ratio=1.0,
                    details={
                        "reason": "aspect_ratio_mismatch",
                        "q_size": (q.width, q.height),
                        "c_size": (c.width, c.height),
                    },
                )

        union_mask = mask1 | mask2
        total_valid = int(np.count_nonzero(union_mask))
        if total_valid == 0:
            return VerifyResult(passed=True, score=1.0, diff_ratio=0.0)

        if self.tolerance >= 0:
            q_lo, q_hi = self._rgb_bounds(rgb1)
            rgb_diff = (rgb2 < q_lo) | (rgb2 > q_hi)
        else:
            rgb_diff = np.abs(rgb1.astype(np.int16) - rgb2.astype(np.int16)) > self.tolerance

        pixel_diff = (
            rgb_diff[:, :, 0]
            | rgb_diff[:, :, 1]
            | rgb_diff[:, :, 2]
            | (mask1 != mask2)
        )
        diff_pixels = int(np.count_nonzero(pixel_diff & union_mask))
        return self._build_result(diff_pixels, total_valid)

    def verify_prepared_batch(
        self, q: PreparedDiffTexture, candidates: list[PreparedDiffTexture]
    ) -> list[VerifyResult]:
        """Vectorized uint8-bounded batch verification for prepared textures against *q*."""
        if not candidates:
            return []

        results: list[VerifyResult | None] = [None] * len(candidates)
        same_shape_indices: list[int] = []
        same_shape_preps: list[PreparedDiffTexture] = []

        for i, c in enumerate(candidates):
            if (c.width, c.height) == (q.width, q.height):
                same_shape_indices.append(i)
                same_shape_preps.append(c)
            else:
                results[i] = self.verify_prepared(q, c)

        if same_shape_preps:
            if len(same_shape_preps) == 1:
                results[same_shape_indices[0]] = self.verify_prepared(q, same_shape_preps[0])
            else:
                c_rgb = np.stack([c.rgb for c in same_shape_preps])
                c_mask = np.stack([c.mask for c in same_shape_preps])
                union_mask = c_mask | q.mask[None, :, :]
                total_valid_arr = np.count_nonzero(union_mask, axis=(1, 2))
                if self.tolerance >= 0:
                    q_lo, q_hi = self._rgb_bounds(q.rgb)
                    rgb_diff = (c_rgb < q_lo[None, :, :, :]) | (c_rgb > q_hi[None, :, :, :])
                else:
                    q_rgb = q.rgb.astype(np.int16)[None, :, :, :]
                    rgb_diff = np.abs(c_rgb.astype(np.int16) - q_rgb) > self.tolerance
                pixel_diff = (
                    rgb_diff[:, :, :, 0]
                    | rgb_diff[:, :, :, 1]
                    | rgb_diff[:, :, :, 2]
                    | (c_mask != q.mask[None, :, :])
                )
                diff_pixels_arr = np.count_nonzero(pixel_diff & union_mask, axis=(1, 2))

                for pos, orig_idx in enumerate(same_shape_indices):
                    results[orig_idx] = self._build_result(
                        int(diff_pixels_arr[pos]), int(total_valid_arr[pos])
                    )

        return [r for r in results if r is not None]

    def verify(self, query_img: Image.Image, cand_img: Image.Image) -> VerifyResult:
        return self.verify_prepared(self.prepare(query_img), self.prepare(cand_img))


class SSIMVerifier(BaseVerifier):
    """Structural Similarity Verifier for legacy baseline comparison."""

    def __init__(self, threshold: float | None = None) -> None:
        self.threshold = threshold if threshold is not None else settings.ssim_threshold

    def verify(self, query_img: Image.Image, cand_img: Image.Image) -> VerifyResult:
        q_rep = inspect_texture(query_img)
        if q_rep.can_auto_upgrade:
            query_img = single2double(query_img)

        c_rep = inspect_texture(cand_img)
        if c_rep.can_auto_upgrade:
            cand_img = single2double(cand_img)

        score = compute_ssim(query_img, cand_img)
        score_norm = round(float(score), 4)
        passed = score_norm >= self.threshold
        return VerifyResult(
            passed=passed,
            score=score_norm,
            diff_ratio=round(max(0.0, 1.0 - score_norm), 4),
            details={"ssim": score_norm},
        )


def get_verifier(
    verifier_type: Literal["diffmask", "ssim"] | str | None = None,
) -> BaseVerifier:
    """Factory creating the configured Verifier instance."""
    vtype = verifier_type or settings.verifier_type
    if vtype == "diffmask":
        return DiffMaskVerifier()
    elif vtype == "ssim":
        return SSIMVerifier()
    raise ValueError(f"Unknown verifier_type: '{vtype}'. Expected 'diffmask' or 'ssim'.")
