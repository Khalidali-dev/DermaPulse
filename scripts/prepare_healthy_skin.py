#!/usr/bin/env python3
"""
Prepare the 25th class (`healthy_skin`) for DermaPulse.

Fetches clean, normal human skin photographs across varied body areas,
lighting conditions, and skin tones from Wikimedia Commons, filters out
diagrams/lesions/rashes/non-skin items, verifies image integrity with PIL,
deduplicates by SHA-256, and splits 80/20 into:
  - dataset/train/healthy_skin/
  - dataset/test/healthy_skin/
"""

import argparse
import hashlib
import io
import json
import os
import random
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = REPO_ROOT / "dataset" / "train" / "healthy_skin"
TEST_DIR = REPO_ROOT / "dataset" / "test" / "healthy_skin"

USER_AGENT = "DermaPulseDatasetPrep/1.0 (https://github.com/dermapulse; educational)"

SEARCH_QUERIES = [
    "human skin texture close up",
    "human forearm skin",
    "human hand back skin",
    "human wrist skin",
    "human arm skin",
    "human leg skin",
    "human shoulder skin",
    "human neck skin",
    "human cheek skin",
    "human palm skin",
    "normal human skin",
    "human ankle skin",
    "human back skin",
    "human knee skin",
    "human elbow skin",
]

EXCLUDE_KEYWORDS = {
    "rash", "lesion", "melanoma", "eczema", "psoriasis", "acne", "wart",
    "ulcer", "burn", "scar", "tattoo", "diagram", "illustration", "histology",
    "microscop", "chart", "map", "logo", "icon", "drawing", "painting",
    "fungal", "ringworm", "herpes", "blister", "hives", "urticaria", "tumor",
    "carcinoma", "keratosis", "dermatitis", "impetigo", "cellulitis", "lupus",
    "vitiligo", "scabies", "bite", "wound", "cut", "bruise", "sutur", "surgery",
    "animal", "leather", "fruit", "potato", "orange", "apple", "snake", "fish",
    "chicken", "pork", "beef", "meat", "cloth", "fabric", "wood", "stone",
}


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_hf_healthy_skin(target: int) -> list[dict]:
    raise RuntimeError(
        "DISABLED: MegPaulson/Healthy_Skin contains abnormal/clinical skin "
        "(lesions, wounds, stitches, rashes) and must not be used for healthy_skin. "
        "Provide verified normal, lesion-free, rash-free, wound-free skin images manually."
    )


def download_and_validate(url: str) -> tuple[bytes, str] | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as resp:
        raw = resp.read()
    if HAS_PIL:
        with Image.open(io.BytesIO(raw)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            if rgb.width < 224 or rgb.height < 224:
                return None
            out = io.BytesIO()
            rgb.save(out, format="JPEG", quality=92)
            jpg_bytes = out.getvalue()
    else:
        with tempfile.NamedTemporaryFile(suffix=".img", delete=False) as tmp_in:
            tmp_in.write(raw)
            in_path = tmp_in.name
        out_path = in_path + ".jpg"
        try:
            proc = subprocess.run(
                ["sips", "-s", "format", "jpeg", in_path, "--out", out_path],
                capture_output=True, text=True, timeout=15
            )
            if proc.returncode != 0 or not os.path.exists(out_path):
                return None
            info = subprocess.run(
                ["sips", "-g", "pixelWidth", "-g", "pixelHeight", out_path],
                capture_output=True, text=True, timeout=10
            ).stdout
            w = h = 0
            for line in info.splitlines():
                if "pixelWidth:" in line:
                    w = int(line.split(":")[-1].strip())
                elif "pixelHeight:" in line:
                    h = int(line.split(":")[-1].strip())
            if w < 224 or h < 224:
                return None
            jpg_bytes = Path(out_path).read_bytes()
        finally:
            for p in (in_path, out_path):
                if os.path.exists(p):
                    os.remove(p)
    sha = hashlib.sha256(jpg_bytes).hexdigest()
    return jpg_bytes, sha


def search_openverse(query: str, page_size: int = 20) -> list[dict]:
    params = urllib.parse.urlencode({
        "q": query,
        "page_size": str(page_size),
        "mature": "false",
    })
    url = f"https://api.openverse.org/v1/images/?{params}"
    data = fetch_json(url)
    results = []
    for item in data.get("results", []):
        title = (item.get("title") or "") + " " + " ".join(
            t.get("name", "") for t in (item.get("tags") or []) if isinstance(t, dict)
        )
        title_lower = title.lower()
        if any(kw in title_lower for kw in EXCLUDE_KEYWORDS):
            continue
        width = item.get("width") or 0
        height = item.get("height") or 0
        if width < 224 or height < 224:
            continue
        img_url = item.get("url") or item.get("thumbnail")
        if img_url:
            results.append({"title": item.get("title", ""), "url": img_url})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare healthy_skin dataset split.")
    parser.add_argument("--target", type=int, default=250, help="Target total images (default: 250)")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio (default: 0.8)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/test split")
    args = parser.parse_args()

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    candidates = []
    seen_urls = set()
    for q in SEARCH_QUERIES:
        try:
            hits = search_openverse(q, page_size=20)
            for h in hits:
                if h["url"] not in seen_urls:
                    seen_urls.add(h["url"])
                    candidates.append(h)
        except Exception as e:
            print(f"[warn] search failed for {q!r}: {e}")
        time.sleep(1.5)

    print(f"Found {len(candidates)} candidate URLs. Downloading up to {args.target}...")
    random.Random(args.seed).shuffle(candidates)

    seen_hashes = set()
    saved_images: list[tuple[str, bytes]] = []
    for item in candidates:
        if len(saved_images) >= args.target:
            break
        try:
            res = download_and_validate(item["url"])
            if res is None:
                continue
            jpg_bytes, sha = res
            if sha in seen_hashes:
                continue
            seen_hashes.add(sha)
            saved_images.append((sha[:16], jpg_bytes))
        except Exception:
            continue
        time.sleep(0.1)

    random.Random(args.seed).shuffle(saved_images)
    split_idx = int(len(saved_images) * args.train_ratio)
    train_items = saved_images[:split_idx]
    test_items = saved_images[split_idx:]

    for name, data in train_items:
        (TRAIN_DIR / f"healthy_{name}.jpg").write_bytes(data)
    for name, data in test_items:
        (TEST_DIR / f"healthy_{name}.jpg").write_bytes(data)

    print(f"Saved {len(train_items)} train images to {TRAIN_DIR}")
    print(f"Saved {len(test_items)} test images to {TEST_DIR}")
    print(f"Total healthy_skin images: {len(saved_images)}")


if __name__ == "__main__":
    main()
