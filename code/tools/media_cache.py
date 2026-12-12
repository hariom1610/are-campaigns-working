"""One-time offline media indexer for all unique assets in dataset/media/."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CACHE_DIR, DATASET_DIR, MEDIA_INDEX_PATH
from data_loader import DatasetStore
from llm_client import BoundedLLMClient


def _slug_to_summary(media_path: str) -> str:
    stem = Path(media_path).stem
    # Strip trailing numeric ID
    parts = stem.split("-")
    if parts and parts[-1].isdigit():
        parts = parts[:-1]
    return " ".join(parts).replace("_", " ")


def build_media_index(force: bool = False) -> dict[str, Any]:
    """Index all unique media files referenced in ads.sqlite into code/cache/media_index.json."""
    if MEDIA_INDEX_PATH.exists() and not force:
        return json.loads(MEDIA_INDEX_PATH.read_text(encoding="utf-8"))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    store = DatasetStore.load()
    llm = BoundedLLMClient()

    index: dict[str, Any] = {}
    unique_paths = sorted({ad["media_path"] for ad in store.ads_by_id.values() if ad.get("media_path")})

    for rel_path in unique_paths:
        full_path = DATASET_DIR / rel_path
        ext = full_path.suffix.lower()
        media_type = "video" if ext == ".mp4" else "image" if ext in (".jpg", ".jpeg", ".png") else "other"

        linked_ads = [ad for ad in store.ads_by_id.values() if ad.get("media_path") == rel_path]
        ad_copy = linked_ads[0].get("ad_copy") if linked_ads else ""
        cta = linked_ads[0].get("cta") if linked_ads else ""
        brand = linked_ads[0].get("brand") if linked_ads else ""

        visual_summary = _slug_to_summary(rel_path)
        if llm.enabled and full_path.exists() and media_type in ("image", "video"):
            mime = "image/jpeg" if media_type == "image" else "video/mp4"
            prompt = (
                f"Inspect this {brand} ad {media_type}. Copy: {ad_copy!r}. CTA: {cta!r}. "
                "Briefly describe the opening scene, key visual product/offer details, and any on-screen text in 2 sentences."
            )
            desc = llm.generate_text(prompt, media_bytes=full_path.read_bytes(), mime_type=mime)
            if desc:
                visual_summary = desc

        index[rel_path] = {
            "media_path": rel_path,
            "media_type": media_type,
            "exists": full_path.exists(),
            "size_bytes": full_path.stat().st_size if full_path.exists() else 0,
            "brand": brand,
            "slug_summary": _slug_to_summary(rel_path),
            "visual_summary": visual_summary,
        }

    MEDIA_INDEX_PATH.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    return index


if __name__ == "__main__":
    idx = build_media_index(force="--force" in sys.argv)
    print(f"Indexed {len(idx)} unique media assets -> {MEDIA_INDEX_PATH}")
