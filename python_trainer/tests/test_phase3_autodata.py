"""Phase 3 security, auto-dataset sources, auto-labeler, CLIP/pHash, and builder tests."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python_trainer.auto_dataset import (  # noqa: E402
    ClipRoiVerifier,
    DatasetBuilder,
    DetectedBox,
    HeuristicColorContourLabeler,
    LabeledItem,
    NegativeMiner,
    PerceptualDeduplicator,
    SafetyError,
    compute_phash_64,
    hamming_distance,
    safe_download,
    safe_extract_archive,
    sanitize_class_name,
    validate_image_bytes,
    validate_url,
)
from python_trainer.auto_dataset.sources.kaggle_src import KaggleDatasetSource  # noqa: E402
from python_trainer.auto_dataset.sources.safe_web_src import SafeWebImageSource, StaticUrlListProvider  # noqa: E402
from python_trainer.auto_dataset.sources.standard_datasets_src import load_coco_subset  # noqa: E402


def _make_jpeg_bytes(size: tuple[int, int] = (160, 160), color: tuple[int, int, int] = (200, 40, 40)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status_code: int, body: bytes = b"", headers: dict[str, str] | None = None):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 65536):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeSession:
    def __init__(self, responses: dict[str, _FakeResponse]):
        self.responses = responses

    def get(self, url: str, stream: bool = True, timeout: float = 10.0, allow_redirects: bool = False):
        assert allow_redirects is False
        return self.responses[url]


def test_safety_blocks_ssrf_fake_image_zip_slip_and_injection() -> None:
    # 1. Class name injection
    assert sanitize_class_name("red cube") == "red_cube"
    for bad_name in ["../etc/passwd", "cup; rm -rf /", "a|b", "obj\nname", ""]:
        with pytest.raises(SafetyError):
            sanitize_class_name(bad_name)

    # 2. SSRF URL guard
    for bad_url in [
        "http://127.0.0.1/secret.jpg",
        "https://127.0.0.1/secret.jpg",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.5/internal.jpg",
        "https://192.168.1.1/cam.jpg",
        "https://localhost/test.jpg",
        "https://user:pass@example.com/a.jpg",
        "file:///etc/passwd",
    ]:
        with pytest.raises(SafetyError):
            validate_url(bad_url, allow_http=False, resolve_dns=False)

    # 3. Magic bytes spoofed executable renamed to .jpg
    with pytest.raises(SafetyError):
        validate_image_bytes(b"MZ\x90\x00FAKE_EXE_PAYLOAD")

    # 4. SSRF via 302 redirect
    sess = _FakeSession(
        {
            "https://93.184.216.34/start.jpg": _FakeResponse(
                302, headers={"Location": "https://169.254.169.254/secret"}
            ),
            "https://93.184.216.34/ok.jpg": _FakeResponse(200, body=_make_jpeg_bytes()),
        }
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with pytest.raises(SafetyError):
            safe_download(
                "https://93.184.216.34/start.jpg",
                tmp_path / "out.jpg",
                allowed_dir=tmp_path,
                session=sess,
                resolve_dns=False,
            )
        saved = safe_download(
            "https://93.184.216.34/ok.jpg",
            tmp_path / "ok.jpg",
            allowed_dir=tmp_path,
            session=sess,
            resolve_dns=False,
        )
        assert saved.exists()

        # 5. Zip-Slip attack
        evil_zip = tmp_path / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../../etc/passwd", "root:x:0:0")
        with pytest.raises(SafetyError):
            safe_extract_archive(evil_zip, tmp_path / "extract")


def test_kaggle_coco_and_safe_web_sources() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # Kaggle mock API client producing a YOLO dataset zip
        zip_dir = tmp_path / "kaggle_fake_repo"
        zip_dir.mkdir()
        img_bytes = _make_jpeg_bytes((160, 160), (220, 30, 30))

        class _FakeKaggleApi:
            def dataset_download_files(self, slug: str, path: str, unzip: bool = False, quiet: bool = True):
                out_zip = Path(path) / "ds.zip"
                with zipfile.ZipFile(out_zip, "w") as zf:
                    zf.writestr("data.yaml", "names:\n  0: cube\n  1: bottle\n")
                    zf.writestr("images/img1.jpg", img_bytes)
                    zf.writestr("labels/img1.txt", "0 0.5 0.5 0.4 0.4\n")

        ksrc = KaggleDatasetSource({"red_cube": 0}, synonyms={"cube": "red_cube"}, api_client=_FakeKaggleApi())
        samples = ksrc.fetch_dataset("demo-owner/b2-sample-ds", tmp_path / "k_work")
        assert len(samples) == 1
        assert samples[0].class_labels[0][0] == 0

        with pytest.raises(SafetyError):
            ksrc.fetch_dataset("bad;slug/name", tmp_path / "k_bad")

        # COCO subset loader
        coco_imgs = tmp_path / "coco_imgs"
        coco_imgs.mkdir()
        (coco_imgs / "c1.jpg").write_bytes(img_bytes)
        coco_json = tmp_path / "instances.json"
        coco_json.write_text(
            json.dumps(
                {
                    "images": [{"id": 1, "file_name": "c1.jpg", "width": 160, "height": 160}],
                    "categories": [{"id": 10, "name": "bottle"}],
                    "annotations": [{"id": 1, "image_id": 1, "category_id": 10, "bbox": [20, 40, 40, 80]}],
                }
            ),
            encoding="utf-8",
        )
        coco_samples = load_coco_subset(coco_json, coco_imgs, {"water_bottle": 1}, synonyms={"bottle": "water_bottle"})
        assert len(coco_samples) == 1
        cls_id, cx, cy, w, h = coco_samples[0].class_labels[0]
        assert cls_id == 1
        assert pytest.approx(cx, abs=1e-4) == 40 / 160
        assert pytest.approx(cy, abs=1e-4) == 80 / 160

        # Safe web collector ignores evil URL and keeps valid image
        provider = StaticUrlListProvider(
            {"red cube": ["https://127.0.0.1/evil.jpg", "https://93.184.216.34/good.jpg"]}
        )
        sess = _FakeSession({"https://93.184.216.34/good.jpg": _FakeResponse(200, body=img_bytes)})
        web_src = SafeWebImageSource(provider, min_size=(128, 128), session=sess, resolve_dns=False)
        saved_paths, stats = web_src.collect("red cube", limit=2, output_dir=tmp_path / "web")
        assert len(saved_paths) == 1
        assert stats["rejected"] >= 1


def test_auto_labeler_phash_clip_and_dataset_builder() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        rng = np.random.default_rng(7)

        # Create 10 distinct synthetic positive images + 1 near-duplicate
        pos_items: list[LabeledItem] = []
        labeler = HeuristicColorContourLabeler()
        for i in range(10):
            arr = rng.integers(10, 45, size=(160, 160, 3), dtype=np.uint8)
            x0, y0 = 20 + (i % 5) * 14, 20 + (i // 5) * 35
            arr[y0 : y0 + 50, x0 : x0 + 50] = (230, 30, 30)
            p = tmp_path / f"pos_{i}.jpg"
            Image.fromarray(arr).save(p, format="JPEG", quality=92)
            boxes = labeler.label_batch([Image.open(p).convert("RGB")], ["red_cube"], score_threshold=0.25)[0]
            assert len(boxes) >= 1
            for b in boxes:
                assert 0.0 <= b.cx <= 1.0 and 0.0 <= b.cy <= 1.0
                assert 0.0 < b.w <= 1.0 and 0.0 < b.h <= 1.0
            pos_items.append(LabeledItem(image_path=p, boxes=[boxes[0].to_yolo_tuple()]))

        # Near-duplicate detection via pHash
        base_img = Image.open(pos_items[0].image_path).convert("RGB")
        dup_img = base_img.resize((120, 120), Image.Resampling.BILINEAR)
        assert hamming_distance(compute_phash_64(base_img), compute_phash_64(dup_img)) <= 4
        dedup = PerceptualDeduplicator(max_hamming_dist=4)
        assert dedup.is_duplicate(base_img)[0] is False
        assert dedup.is_duplicate(dup_img)[0] is True

        # Add duplicate to builder input -> builder must drop duplicate
        dup_path = tmp_path / "pos_0_dup.jpg"
        dup_img.save(dup_path, format="JPEG", quality=85)
        pos_items.append(LabeledItem(image_path=dup_path, boxes=pos_items[0].boxes))

        # CLIP verifier mock filters out low-similarity background box
        verifier = ClipRoiVerifier(
            scorer_fn=lambda crop, cls, negs: (0.45, 0.12) if np.asarray(crop).mean() > 50 else (0.10, 0.35)
        )
        kept_boxes = verifier.filter_boxes(
            base_img,
            [
                DetectedBox(0, "red_cube", 0.9, 0.3, 0.3, 0.3, 0.3),
                DetectedBox(0, "red_cube", 0.6, 0.9, 0.9, 0.1, 0.1),
            ],
        )
        assert len(kept_boxes) == 1

        # Negative miner + DatasetBuilder
        out_ds = tmp_path / "dataset"
        builder = DatasetBuilder(class_names=["red_cube"], negative_ratio=0.15, split_ratios=(0.8, 0.1, 0.1))
        stats = builder.build(pos_items, out_ds)
        assert stats["negative_images"] >= 1
        assert stats["duplicates_removed"] >= 1
        assert (out_ds / "data.yaml").exists()
        with (out_ds / "data.yaml").open("r", encoding="utf-8") as handle:
            data_cfg = yaml.safe_load(handle)
        assert data_cfg["nc"] == 1

        # Verify every image has matching label file and at least one 0-byte negative label
        empty_labels = 0
        for split in ["train", "val", "test"]:
            imgs = list((out_ds / "images" / split).glob("*"))
            for img_p in imgs:
                lbl_p = out_ds / "labels" / split / f"{img_p.stem}.txt"
                assert lbl_p.exists()
                if lbl_p.stat().st_size == 0:
                    empty_labels += 1
        assert empty_labels == stats["negative_images"]

        # Hard-negative mining helper
        miner = NegativeMiner()
        fake_bg = [tmp_path / "bg1.jpg", tmp_path / "bg2.jpg"]
        hard = miner.mine_hard_negatives_from_predictions(
            fake_bg,
            {str(fake_bg[0]): [{"confidence": 0.45}], str(fake_bg[1]): [{"confidence": 0.10}]},
            conf_threshold=0.30,
        )
        assert hard == [fake_bg[0]]
