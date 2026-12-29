"""Leak-free YOLO dataset builder with pHash deduplication and negative injection.

Constructs a standard Ultralytics/YOLO dataset layout (`images/{train,val,test}`,
`labels/{train,val,test}`, `data.yaml`, `dataset_stats.json`) while ensuring:
- Sanitized class names via `sanitize_class_name`
- Perceptual-hash (pHash) deduplication and group-aware splitting (0% train/val/test leakage)
- Automatic negative background injection with strictly 0-byte `.txt` label files
- Stratified splitting across classes and negative samples
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
import tempfile
from typing import Any

from PIL import Image
import yaml

from .clip_filter import compute_phash_64, hamming_distance
from .negative_miner import NegativeMiner
from .safety import sanitize_class_name

__all__ = ["LabeledItem", "DatasetBuilder"]

_SPLITS = ("train", "val", "test")


@dataclass
class LabeledItem:
    """Single dataset image item with normalized YOLO bounding boxes."""

    image_path: Path
    boxes: list[tuple[int, float, float, float, float]]
    is_negative: bool = False
    phash: int | None = None


class DatasetBuilder:
    """Builds a stratified, leak-free YOLO dataset with negative background samples."""

    def __init__(
        self,
        class_names: list[str],
        negative_ratio: float = 0.15,
        split_ratios: tuple[float, float, float] = (0.80, 0.10, 0.10),
        dedup_hamming: int = 4,
        seed: int = 42,
    ) -> None:
        if not class_names:
            raise ValueError("class_names must contain at least one class.")

        sanitized_names: list[str] = []
        seen_names: set[str] = set()
        for raw_name in class_names:
            clean = sanitize_class_name(raw_name)
            if clean in seen_names:
                raise ValueError(f"Duplicate sanitized class name: {clean!r}")
            seen_names.add(clean)
            sanitized_names.append(clean)

        if not (0.0 <= negative_ratio < 1.0):
            raise ValueError(f"negative_ratio must be in [0.0, 1.0), got {negative_ratio}.")

        if len(split_ratios) != 3:
            raise ValueError(f"split_ratios must be a 3-tuple (train, val, test), got {split_ratios}.")
        if any(r < 0.0 for r in split_ratios):
            raise ValueError(f"split_ratios must be non-negative, got {split_ratios}.")
        ratio_sum = sum(split_ratios)
        if abs(ratio_sum - 1.0) > 1e-4:
            raise ValueError(f"split_ratios must sum to 1.0 (got {ratio_sum:.6f}).")

        if dedup_hamming < 0:
            raise ValueError(f"dedup_hamming must be non-negative, got {dedup_hamming}.")

        self.class_names: list[str] = sanitized_names
        self.negative_ratio: float = float(negative_ratio)
        self.split_ratios: tuple[float, float, float] = (
            float(split_ratios[0]),
            float(split_ratios[1]),
            float(split_ratios[2]),
        )
        self.dedup_hamming: int = int(dedup_hamming)
        self.seed: int = int(seed)
        self.negative_miner = NegativeMiner()

    def build(
        self,
        positive_items: list[LabeledItem],
        output_dir: Path,
        background_source_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Build the YOLO dataset directory, `data.yaml`, and `dataset_stats.json`.

        Args:
            positive_items: Labeled positive image items.
            output_dir: Root directory where the YOLO dataset will be written.
            background_source_dir: Optional directory of real background images for negatives.

        Returns:
            Dictionary containing dataset statistics (also saved to `dataset_stats.json`).
        """
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        # 1. Deduplicate positive items by pHash so no near-duplicates leak across splits.
        deduped_positives, duplicates_removed = self._deduplicate_positives(positive_items)
        num_pos = len(deduped_positives)

        # 2. Compute required negative count: num_neg / (num_pos + num_neg) ~= negative_ratio.
        if self.negative_ratio > 0.0 and num_pos > 0:
            raw_neg = round(num_pos * self.negative_ratio / (1.0 - self.negative_ratio))
            num_neg = max(1, int(raw_neg))
        else:
            num_neg = 0

        # 3. Collect/generate negative images in a temporary staging directory, then split & export.
        with tempfile.TemporaryDirectory(prefix="riot_neg_stage_") as tmp_dir:
            negative_items: list[LabeledItem] = []
            if num_neg > 0:
                neg_paths = self.negative_miner.collect_or_generate_negatives(
                    count=num_neg,
                    output_dir=Path(tmp_dir),
                    source_dir=background_source_dir,
                    seed=self.seed,
                )
                negative_items = [
                    LabeledItem(image_path=p, boxes=[], is_negative=True, phash=None)
                    for p in neg_paths
                ]

            # 4. Stratified split by class key + pHash group.
            split_buckets = self._stratified_group_split(deduped_positives, negative_items)

            # 5. Create YOLO directories, copy images, and write .txt labels.
            for split in _SPLITS:
                (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
                (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

            split_stats: dict[str, dict[str, Any]] = {}
            total_boxes_per_class: Counter[str] = Counter()

            for split in _SPLITS:
                items = split_buckets[split]
                pos_count = 0
                neg_count = 0
                boxes_per_class: dict[str, int] = {name: 0 for name in self.class_names}
                split_total_boxes = 0

                for idx, item in enumerate(items):
                    src_path = Path(item.image_path)
                    suffix = src_path.suffix.lower() if src_path.suffix else ".jpg"
                    stem = f"{split}_{idx:06d}"
                    img_dest = out_root / "images" / split / f"{stem}{suffix}"
                    lbl_dest = out_root / "labels" / split / f"{stem}.txt"

                    shutil.copy2(src_path, img_dest)

                    if item.is_negative:
                        neg_count += 1
                        # Negative images MUST have strictly 0-byte empty label files.
                        lbl_dest.write_bytes(b"")
                    else:
                        pos_count += 1
                        lines: list[str] = []
                        for cls_id, xc, yc, w, h in item.boxes:
                            cid = int(cls_id)
                            if not (0 <= cid < len(self.class_names)):
                                raise ValueError(
                                    f"Box class id {cid} out of range [0, {len(self.class_names) - 1}] "
                                    f"for image {src_path}."
                                )
                            xc_c = min(1.0, max(0.0, float(xc)))
                            yc_c = min(1.0, max(0.0, float(yc)))
                            w_c = min(1.0, max(0.0, float(w)))
                            h_c = min(1.0, max(0.0, float(h)))
                            lines.append(f"{cid} {xc_c:.6f} {yc_c:.6f} {w_c:.6f} {h_c:.6f}")

                            cname = self.class_names[cid]
                            boxes_per_class[cname] += 1
                            total_boxes_per_class[cname] += 1
                            split_total_boxes += 1

                        if lines:
                            lbl_dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
                        else:
                            lbl_dest.write_bytes(b"")

                split_stats[split] = {
                    "total_images": pos_count + neg_count,
                    "positive_images": pos_count,
                    "negative_images": neg_count,
                    "total_boxes": split_total_boxes,
                    "boxes_per_class": boxes_per_class,
                }

        # 6. Export data.yaml using yaml.safe_dump.
        data_yaml_path = out_root / "data.yaml"
        data_yaml_payload = {
            "path": out_root.resolve().as_posix(),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(self.class_names),
            "names": {i: name for i, name in enumerate(self.class_names)},
        }
        data_yaml_path.write_text(
            yaml.safe_dump(data_yaml_payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        # 7. Export dataset_stats.json.
        total_pos = sum(split_stats[s]["positive_images"] for s in _SPLITS)
        total_neg = sum(split_stats[s]["negative_images"] for s in _SPLITS)
        total_images = total_pos + total_neg
        actual_neg_ratio = round(total_neg / total_images, 6) if total_images > 0 else 0.0

        stats_path = out_root / "dataset_stats.json"
        stats: dict[str, Any] = {
            "total_images": total_images,
            "positive_images": total_pos,
            "negative_images": total_neg,
            "duplicates_removed": duplicates_removed,
            "negative_ratio_target": self.negative_ratio,
            "negative_ratio_actual": actual_neg_ratio,
            "nc": len(self.class_names),
            "class_names": list(self.class_names),
            "splits": split_stats,
            "boxes_per_class_total": {
                name: int(total_boxes_per_class.get(name, 0)) for name in self.class_names
            },
            "data_yaml": str(data_yaml_path),
            "stats_file": str(stats_path),
        }
        stats_path.write_text(
            json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        return stats

    def _deduplicate_positives(
        self,
        positive_items: list[LabeledItem],
    ) -> tuple[list[LabeledItem], int]:
        """Compute pHashes and collapse near-duplicate positive clusters via union-find.

        Keeping a single representative per connected component under
        `hamming_distance <= self.dedup_hamming` guarantees 0% near-duplicate leakage
        between Train, Val, and Test.
        """
        n = len(positive_items)
        if n == 0:
            return [], 0

        enriched: list[LabeledItem] = []
        for item in positive_items:
            img_path = Path(item.image_path)
            ph = item.phash if item.phash is not None else self._compute_phash(img_path)
            enriched.append(
                LabeledItem(
                    image_path=img_path,
                    boxes=list(item.boxes),
                    is_negative=False,
                    phash=int(ph),
                )
            )

        # Union-Find over near-duplicate pairs so transitive clusters are also collapsed.
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(n):
            hi = enriched[i].phash
            assert hi is not None
            for j in range(i + 1, n):
                hj = enriched[j].phash
                assert hj is not None
                if hamming_distance(hi, hj) <= self.dedup_hamming:
                    union(i, j)

        clusters: dict[int, list[int]] = defaultdict(list)
        for idx in range(n):
            clusters[find(idx)].append(idx)

        deduped: list[LabeledItem] = []
        for member_indices in clusters.values():
            # Pick the representative with the most boxes (tie-break by earliest index).
            best_idx = max(member_indices, key=lambda idx: (len(enriched[idx].boxes), -idx))
            deduped.append(enriched[best_idx])

        duplicates_removed = n - len(deduped)
        return deduped, duplicates_removed

    @staticmethod
    def _compute_phash(image_path: Path) -> int:
        """Compute 64-bit pHash, compatible with both Path-based and PIL.Image-based APIs."""
        try:
            return int(compute_phash_64(image_path))
        except (TypeError, AttributeError):
            with Image.open(image_path) as img:
                return int(compute_phash_64(img))

    def _stratified_group_split(
        self,
        positive_items: list[LabeledItem],
        negative_items: list[LabeledItem],
    ) -> dict[str, list[LabeledItem]]:
        """Split positive pHash groups and negative items into train/val/test by class stratum."""
        rng = random.Random(self.seed)

        # Compute global class frequency across positive items for rarest-class stratification.
        class_freq: Counter[int] = Counter()
        for item in positive_items:
            for box in item.boxes:
                class_freq[int(box[0])] += 1

        # Group positive items by pHash cluster key (defensive against identical hashes).
        phash_groups: dict[int, list[LabeledItem]] = defaultdict(list)
        for item in positive_items:
            key = item.phash if item.phash is not None else hash(item.image_path)
            phash_groups[key].append(item)

        strata: dict[str, list[list[LabeledItem]]] = defaultdict(list)
        for group in phash_groups.values():
            class_ids = [int(box[0]) for it in group for box in it.boxes]
            if class_ids:
                rarest_cls = min(class_ids, key=lambda cid: (class_freq[cid], cid))
                strat_key = f"class_{rarest_cls}"
            else:
                strat_key = "__unlabeled_pos__"
            strata[strat_key].append(group)

        for neg_item in negative_items:
            strata["__negative__"].append([neg_item])

        buckets: dict[str, list[LabeledItem]] = {s: [] for s in _SPLITS}

        for strat_key in sorted(strata.keys()):
            groups = list(strata[strat_key])
            rng.shuffle(groups)
            counts = self._allocate_split_counts(len(groups))

            offset = 0
            for split, cnt in zip(_SPLITS, counts):
                for grp in groups[offset : offset + cnt]:
                    buckets[split].extend(grp)
                offset += cnt

        return buckets

    def _allocate_split_counts(self, total: int) -> tuple[int, int, int]:
        """Allocate `total` groups across (train, val, test) using largest-remainder rounding."""
        if total <= 0:
            return (0, 0, 0)

        exact = [total * r for r in self.split_ratios]
        floors = [int(x) for x in exact]
        remainder = total - sum(floors)

        if remainder > 0:
            order = sorted(
                range(3),
                key=lambda i: (exact[i] - floors[i], self.split_ratios[i], -i),
                reverse=True,
            )
            for idx in order[:remainder]:
                floors[idx] += 1

        # If total >= 1 and train ratio > 0, guarantee at least 1 group in train.
        if total >= 1 and self.split_ratios[0] > 0.0 and floors[0] == 0:
            donor = max((1, 2), key=lambda i: floors[i])
            if floors[donor] > 0:
                floors[donor] -= 1
                floors[0] += 1

        return (floors[0], floors[1], floors[2])
