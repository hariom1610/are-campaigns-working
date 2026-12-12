"""One-time offline media indexer for all unique assets in dataset/media/."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CACHE_DIR, DATASET_DIR, MEDIA_INDEX_PATH, MEDIA_USAGE_STATS_PATH
from data_loader import DatasetStore
from llm_client import BoundedLLMClient, UsageTracker

_PREAMBLE_RE = re.compile(
    r"^(?:sure[!,.:\s]+|certainly[!,.:\s]+|of course[!,.:\s]+|"
    r"here(?:'s|’s| is| are)\s+(?:a\s+|the\s+)?(?:brief\s+)?(?:description|summary|2-sentence\s+summary)[^:\n]*[:\s]+)+",
    re.IGNORECASE,
)


def split_media_paths(media_path: str | None) -> list[str]:
    """Split newline-separated carousel media paths into clean relative paths."""
    if not media_path:
        return []
    return [p.strip() for p in str(media_path).splitlines() if p.strip()]


def clean_visual_summary(text: str) -> str:
    """Strip conversational preambles from VLM visual summaries."""
    cleaned = _PREAMBLE_RE.sub("", (text or "").strip()).strip()
    return cleaned


def _slug_to_summary(media_path: str) -> str:
    stem = Path(media_path).stem
    parts = stem.split("-")
    if parts and parts[-1].isdigit():
        parts = parts[:-1]
    return " ".join(parts).replace("_", " ")


def build_media_index(
    force: bool = False,
    tracker: UsageTracker | None = None,
) -> dict[str, Any]:
    """
    Index all unique individual media files referenced in ads.sqlite into code/cache/media_index.json.
    When `force` is False, reuses existing clean single-file entries, strips any conversational
    preambles from existing entries, and indexes only missing individual files.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    store = DatasetStore.load()

    # Collect all unique individual media paths (splitting multi-line carousel paths)
    path_to_ads: dict[str, list[dict[str, Any]]] = {}
    for ad in store.ads_by_id.values():
        for rel_path in split_media_paths(ad.get("media_path")):
            path_to_ads.setdefault(rel_path, []).append(ad)
    unique_paths = sorted(path_to_ads.keys())

    existing: dict[str, Any] = {}
    if MEDIA_INDEX_PATH.exists() and not force:
        raw_existing = json.loads(MEDIA_INDEX_PATH.read_text(encoding="utf-8"))
        # Drop legacy multi-line keys; keep clean single-file entries
        existing = {
            k: v for k, v in raw_existing.items() if "\n" not in k and k in path_to_ads
        }

    # Check if everything is already indexed and clean
    all_present = all(p in existing for p in unique_paths)
    needs_preamble_clean = any(
        clean_visual_summary(v.get("visual_summary", "")) != v.get("visual_summary", "")
        for v in existing.values()
    )
    if not force and all_present and not needs_preamble_clean and len(existing) == len(unique_paths):
        return existing

    media_tracker = UsageTracker()
    llm = BoundedLLMClient(tracker=media_tracker)

    index: dict[str, Any] = {}
    for rel_path in unique_paths:
        if not force and rel_path in existing:
            entry = dict(existing[rel_path])
            entry["visual_summary"] = clean_visual_summary(entry.get("visual_summary", ""))
            index[rel_path] = entry
            continue

        full_path = DATASET_DIR / rel_path
        ext = full_path.suffix.lower()
        media_type = (
            "video" if ext == ".mp4" else "image" if ext in (".jpg", ".jpeg", ".png") else "other"
        )

        linked_ads = path_to_ads.get(rel_path, [])
        ad_copy = linked_ads[0].get("ad_copy") if linked_ads else ""
        cta = linked_ads[0].get("cta") if linked_ads else ""
        brand = linked_ads[0].get("brand") if linked_ads else ""

        visual_summary = _slug_to_summary(rel_path)
        if llm.enabled and full_path.exists() and media_type in ("image", "video"):
            mime = "image/jpeg" if media_type == "image" else "video/mp4"
            prompt = (
                f"Inspect this {brand} ad {media_type}. Copy: {ad_copy!r}. CTA: {cta!r}. "
                "Output ONLY 2 concise factual sentences describing the opening scene, "
                "product/visual framing, and visible on-screen text. "
                "Do not start with 'Sure!' or 'Here is...'."
            )
            desc = llm.generate_text(prompt, media_bytes=full_path.read_bytes(), mime_type=mime)
            if desc:
                cleaned = clean_visual_summary(desc)
                if cleaned:
                    visual_summary = cleaned

        index[rel_path] = {
            "media_path": rel_path,
            "media_type": media_type,
            "exists": full_path.exists(),
            "size_bytes": full_path.stat().st_size if full_path.exists() else 0,
            "brand": brand,
            "slug_summary": _slug_to_summary(rel_path),
            "visual_summary": visual_summary,
        }

    MEDIA_INDEX_PATH.write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    if media_tracker.by_model:
        MEDIA_USAGE_STATS_PATH.write_text(
            json.dumps(media_tracker.to_dict(), indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        if tracker is not None:
            tracker.merge(media_tracker)

    return index


if __name__ == "__main__":
    idx = build_media_index(force="--force" in sys.argv)
    print(f"Indexed {len(idx)} unique media assets -> {MEDIA_INDEX_PATH}")
