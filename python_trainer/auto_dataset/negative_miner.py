"""Negative background image collection, synthesis, and hard-negative mining.

Supplies clean negative (background-only) images so object detectors learn to
reject false positives, and mines hard negatives from model predictions for
targeted retraining.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

__all__ = ["NegativeMiner"]

_VALID_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})


class NegativeMiner:
    """Collects, synthesizes, and mines hard-negative background images."""

    def collect_or_generate_negatives(
        self,
        count: int,
        output_dir: Path,
        source_dir: Path | None = None,
        image_size: tuple[int, int] = (320, 320),
        seed: int = 42,
    ) -> list[Path]:
        """Collect up to `count` clean RGB backgrounds from `source_dir` and synthesize the rest.

        Args:
            count: Total number of negative images to produce.
            output_dir: Destination directory for the saved negative images.
            source_dir: Optional directory containing real background images.
            image_size: `(width, height)` for synthesized negative images.
            seed: Deterministic RNG seed for synthetic generation.

        Returns:
            List of `Path` objects pointing to the saved negative images.
        """
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}.")
        width, height = int(image_size[0]), int(image_size[1])
        if width <= 0 or height <= 0:
            raise ValueError(f"image_size dimensions must be positive, got {image_size}.")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if count == 0:
            return []

        collected: list[Path] = []

        if source_dir is not None:
            src_root = Path(source_dir)
            if src_root.is_dir():
                candidates = sorted(
                    (
                        p
                        for p in src_root.rglob("*")
                        if p.is_file() and p.suffix.lower() in _VALID_IMAGE_SUFFIXES
                    ),
                    key=lambda p: p.as_posix(),
                )
                for src_path in candidates:
                    if len(collected) >= count:
                        break
                    dest_path = out_dir / f"neg_src_{len(collected):04d}.jpg"
                    try:
                        with Image.open(src_path) as img:
                            rgb = img.convert("RGB")
                            rgb.save(dest_path, format="JPEG", quality=92)
                        collected.append(dest_path)
                    except Exception:
                        continue

        remaining = count - len(collected)
        if remaining > 0:
            rng = np.random.default_rng(seed)
            generators = (
                self._gen_lighting_gradient,
                self._gen_gaussian_poisson_grain,
                self._gen_checkerboard_pattern,
                self._gen_cast_shadow_streaks,
                self._gen_flat_noisy_shapes,
            )
            for idx in range(remaining):
                gen_fn = generators[idx % len(generators)]
                img = gen_fn(width, height, rng)
                dest_path = out_dir / f"neg_synth_{idx:04d}.jpg"
                img.convert("RGB").save(dest_path, format="JPEG", quality=92)
                collected.append(dest_path)

        return collected

    def mine_hard_negatives_from_predictions(
        self,
        bg_image_paths: list[Path],
        predictions_by_path: dict[str, list[dict[str, Any]]],
        conf_threshold: float = 0.30,
    ) -> list[Path]:
        """Identify negative background images that triggered false-positive detections.

        Args:
            bg_image_paths: Candidate background image paths.
            predictions_by_path: Mapping from image path string to list of prediction dicts.
                Each prediction dict is expected to carry a confidence score under
                `"confidence"`, `"conf"`, or `"score"`.
            conf_threshold: Minimum confidence score to count as a hard negative.

        Returns:
            Deduplicated list of `Path` objects whose predictions met or exceeded
            `conf_threshold`, preserving input order.
        """
        hard_negatives: list[Path] = []
        seen: set[Path] = set()

        for raw_path in bg_image_paths:
            path = Path(raw_path)
            if path in seen:
                continue

            preds = self._lookup_predictions(path, predictions_by_path)
            if not preds:
                continue

            triggered = False
            for pred in preds:
                if not isinstance(pred, dict):
                    continue
                score = pred.get("confidence", pred.get("conf", pred.get("score")))
                if score is None:
                    continue
                try:
                    if float(score) >= conf_threshold:
                        triggered = True
                        break
                except (TypeError, ValueError):
                    continue

            if triggered:
                seen.add(path)
                hard_negatives.append(path)

        return hard_negatives

    @staticmethod
    def _lookup_predictions(
        path: Path,
        predictions_by_path: dict[str, list[dict[str, Any]]],
    ) -> list[dict[str, Any]] | None:
        """Resolve predictions for `path` across common path string representations."""
        keys = [str(path), path.as_posix()]
        try:
            resolved = path.resolve()
            keys.extend([str(resolved), resolved.as_posix()])
        except OSError:
            pass
        keys.append(path.name)

        for key in keys:
            if key in predictions_by_path:
                return predictions_by_path[key]
        return None

    @staticmethod
    def _gen_lighting_gradient(
        width: int,
        height: int,
        rng: np.random.Generator,
    ) -> Image.Image:
        """Generate a smooth directional/radial lighting gradient with subtle sensor noise."""
        xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
        ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)

        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        proj = grid_x * np.cos(angle) + grid_y * np.sin(angle)
        proj = (proj - proj.min()) / max(float(proj.max() - proj.min()), 1e-6)

        c1 = rng.uniform(20.0, 235.0, size=(1, 1, 3)).astype(np.float32)
        c2 = rng.uniform(20.0, 235.0, size=(1, 1, 3)).astype(np.float32)
        canvas = c1 * (1.0 - proj[:, :, None]) + c2 * proj[:, :, None]

        noise = rng.normal(0.0, float(rng.uniform(2.0, 8.0)), size=canvas.shape).astype(np.float32)
        arr = np.clip(canvas + noise, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    @staticmethod
    def _gen_gaussian_poisson_grain(
        width: int,
        height: int,
        rng: np.random.Generator,
    ) -> Image.Image:
        """Generate textured background with combined Gaussian and Poisson shot noise."""
        base_color = rng.uniform(30.0, 220.0, size=(1, 1, 3)).astype(np.float32)
        base = np.broadcast_to(base_color, (height, width, 3)).copy()

        lam = np.clip(base / 4.0, 1.0, 64.0)
        poisson_component = (rng.poisson(lam).astype(np.float32) - lam) * 3.0
        gauss_sigma = float(rng.uniform(8.0, 28.0))
        gauss_component = rng.normal(0.0, gauss_sigma, size=(height, width, 3)).astype(np.float32)

        arr = np.clip(base + poisson_component + gauss_component, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    @staticmethod
    def _gen_checkerboard_pattern(
        width: int,
        height: int,
        rng: np.random.Generator,
    ) -> Image.Image:
        """Generate a checkerboard/grid background with mild illumination drift and noise."""
        tile = int(rng.integers(max(8, min(width, height) // 20), max(16, min(width, height) // 5)))
        yy, xx = np.indices((height, width))
        mask = (((xx // tile) + (yy // tile)) % 2) == 0

        c1 = rng.uniform(30.0, 230.0, size=(3,)).astype(np.float32)
        c2 = rng.uniform(30.0, 230.0, size=(3,)).astype(np.float32)
        canvas = np.where(mask[:, :, None], c1, c2)

        noise = rng.normal(0.0, float(rng.uniform(3.0, 12.0)), size=canvas.shape).astype(np.float32)
        arr = np.clip(canvas + noise, 0.0, 255.0).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        if bool(rng.integers(0, 2)):
            img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.5, 1.5))))
        return img

    @staticmethod
    def _gen_cast_shadow_streaks(
        width: int,
        height: int,
        rng: np.random.Generator,
    ) -> Image.Image:
        """Generate a sunlit surface crossed by soft angled cast-shadow streaks."""
        base_color = rng.uniform(90.0, 230.0, size=(1, 1, 3)).astype(np.float32)
        canvas = np.broadcast_to(base_color, (height, width, 3)).copy()

        xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)

        angle = float(rng.uniform(0.0, np.pi))
        coord = grid_x * np.cos(angle) + grid_y * np.sin(angle)

        shadow_mask = np.ones((height, width), dtype=np.float32)
        num_streaks = int(rng.integers(2, 6))
        for _ in range(num_streaks):
            center = float(rng.uniform(-0.85, 0.85))
            half_width = float(rng.uniform(0.06, 0.22))
            darkness = float(rng.uniform(0.35, 0.75))
            dist = np.abs(coord - center)
            band = np.clip((dist - half_width) / 0.08, 0.0, 1.0)
            streak_factor = darkness + (1.0 - darkness) * band
            shadow_mask *= streak_factor

        canvas *= shadow_mask[:, :, None]
        noise = rng.normal(0.0, float(rng.uniform(3.0, 10.0)), size=canvas.shape).astype(np.float32)
        arr = np.clip(canvas + noise, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB").filter(
            ImageFilter.GaussianBlur(radius=float(rng.uniform(0.8, 2.0)))
        )

    @staticmethod
    def _gen_flat_noisy_shapes(
        width: int,
        height: int,
        rng: np.random.Generator,
    ) -> Image.Image:
        """Generate a matte noisy background with soft flat geometric color patches."""
        bg_rgb = tuple(int(v) for v in rng.integers(35, 220, size=3))
        img = Image.new("RGB", (width, height), bg_rgb)
        draw = ImageDraw.Draw(img)

        num_shapes = int(rng.integers(3, 9))
        for _ in range(num_shapes):
            x0 = int(rng.integers(0, max(1, width - 16)))
            y0 = int(rng.integers(0, max(1, height - 16)))
            x1 = int(rng.integers(x0 + 8, min(width, x0 + max(16, width // 2))))
            y1 = int(rng.integers(y0 + 8, min(height, y0 + max(16, height // 2))))
            fill_rgb = tuple(int(v) for v in rng.integers(25, 235, size=3))
            if bool(rng.integers(0, 2)):
                draw.rectangle([x0, y0, x1, y1], fill=fill_rgb)
            else:
                draw.ellipse([x0, y0, x1, y1], fill=fill_rgb)

        arr = np.asarray(img, dtype=np.float32)
        noise = rng.normal(0.0, float(rng.uniform(6.0, 18.0)), size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
