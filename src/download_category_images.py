"""
SoundSense AI - download one photo per sound category for the GUI.

Photos come from Wikimedia Commons (all freely licensed). For each of the
50 categories the script searches Commons with a hand-written query,
takes the first suitable photo, resizes it and saves:

    assets/category_images/<category>.jpg
    assets/category_images/credits.csv   (author, licence, source page)

Existing images are NOT replaced, so you can put your own photo in that
folder (same file name, .jpg or .png) and it will be kept.

    python src/download_category_images.py                 # all missing
    python src/download_category_images.py --only dog,cat --force
    python src/download_category_images.py --only dog --pick 2 --force
        (--pick 2 = use the 2nd search result if the 1st looks wrong)
"""

import argparse
import csv
import io
import re
import time
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "assets" / "category_images"
CREDITS = OUT_DIR / "credits.csv"
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "SoundSenseAI-student-project/1.0 "
                         "(educational; python-requests)"}
SIZE = 400  # longest side in pixels

QUERIES = {
    "airplane": "airliner in flight sky",
    "breathing": "woman deep breath meditation",
    "brushing_teeth": "child brushing teeth",
    "can_opening": "opening soda can",
    "car_horn": "car steering wheel horn",
    "cat": "domestic cat portrait",
    "chainsaw": "chainsaw cutting log",
    "chirping_birds": "sparrow singing on branch",
    "church_bells": "church bell tower bells",
    "clapping": "audience clapping hands",
    "clock_alarm": "alarm clock bells",
    "clock_tick": "mechanical wall clock",
    "coughing": "man coughing",
    "cow": "dairy cow pasture",
    "crackling_fire": "campfire flames night",
    "crickets": "field cricket insect",
    "crow": "carrion crow",
    "crying_baby": "crying baby",
    "dog": "dog barking",
    "door_wood_creaks": "old wooden door open",
    "door_wood_knock": "knocking on wooden door",
    "drinking_sipping": "woman drinking glass of water",
    "engine": "car engine bay",
    "fireworks": "fireworks display night",
    "footsteps": "feet walking shoes pavement",
    "frog": "green frog",
    "glass_breaking": "broken glass shattered",
    "hand_saw": "hand saw cutting wood",
    "helicopter": "helicopter in flight",
    "hen": "hen chicken farm",
    "insects": "bee on flower",
    "keyboard_typing": "hands typing computer keyboard",
    "laughing": "people laughing",
    "mouse_click": "hand on computer mouse",
    "pig": "domestic pig farm",
    "pouring_water": "pouring water into glass",
    "rain": "rain drops falling street",
    "rooster": "rooster crowing",
    "sea_waves": "ocean waves beach",
    "sheep": "sheep flock meadow",
    "siren": "ambulance emergency lights",
    "sneezing": "man sneezing",
    "snoring": "man sleeping in bed",
    "thunderstorm": "lightning thunderstorm",
    "toilet_flush": "flush toilet bathroom",
    "train": "passenger train railway",
    "vacuum_cleaner": "vacuum cleaner",
    "washing_machine": "washing machine laundry",
    "water_drops": "water drop splash",
    "wind": "wind trees blowing",
}


def strip_html(text):
    return re.sub(r"<[^>]+>", "", text or "").strip()


def search(query, limit=12):
    params = {
        "action": "query", "format": "json", "formatversion": 2,
        "generator": "search", "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6, "gsrlimit": limit,
        "prop": "imageinfo", "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": SIZE,
    }
    r = requests.get(API, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", [])
    pages.sort(key=lambda p: p.get("index", 0))
    good = []
    for p in pages:
        info = (p.get("imageinfo") or [{}])[0]
        if info.get("mime") not in ("image/jpeg", "image/png"):
            continue
        w, h = info.get("width", 0), info.get("height", 0)
        if min(w, h) < 300 or not 0.5 <= w / max(h, 1) <= 2.0:
            continue
        meta = info.get("extmetadata", {})
        good.append({
            "title": p["title"],
            "thumb": info.get("thumburl") or info["url"],
            "page": info.get("descriptionurl", ""),
            "author": strip_html(meta.get("Artist", {}).get("value")),
            "license": strip_html(
                meta.get("LicenseShortName", {}).get("value")),
        })
    return good


def save_image(url, path):
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    img = Image.open(io.BytesIO(r.content)).convert("RGB")
    img.thumbnail((SIZE, SIZE))
    img.save(path, "JPEG", quality=88)


def load_credits():
    if not CREDITS.is_file():
        return {}
    with open(CREDITS, newline="", encoding="utf-8") as f:
        return {row["category"]: row for row in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="",
                        help="Comma-separated categories (default: all).")
    parser.add_argument("--force", action="store_true",
                        help="Replace images that already exist.")
    parser.add_argument("--pick", type=int, default=1,
                        help="Use the N-th suitable search result.")
    args = parser.parse_args()

    cats = [c.strip() for c in args.only.split(",") if c.strip()] \
        or list(QUERIES)
    unknown = [c for c in cats if c not in QUERIES]
    if unknown:
        raise SystemExit(f"Unknown categories: {unknown}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    credits = load_credits()
    ok, failed = 0, []

    for cat in cats:
        existing = [OUT_DIR / f"{cat}{ext}" for ext in (".jpg", ".png")]
        if any(p.is_file() for p in existing) and not args.force:
            print(f"  {cat:18s} already present (kept)")
            continue
        try:
            results = search(QUERIES[cat])
            if len(results) < args.pick:
                raise ValueError("no suitable photo found")
            chosen = results[args.pick - 1]
            save_image(chosen["thumb"], OUT_DIR / f"{cat}.jpg")
            credits[cat] = {"category": cat, "file": chosen["title"],
                            "author": chosen["author"],
                            "license": chosen["license"],
                            "source": chosen["page"]}
            ok += 1
            print(f"  {cat:18s} OK  {chosen['title'][:55]}")
        except Exception as exc:
            failed.append(cat)
            print(f"  {cat:18s} FAILED ({exc})")
        time.sleep(0.5)   # be polite to the Commons API

    with open(CREDITS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["category", "file", "author",
                                          "license", "source"])
        w.writeheader()
        for cat in sorted(credits):
            w.writerow(credits[cat])

    print(f"\nDownloaded {ok} image(s). Folder: {OUT_DIR}")
    if failed:
        print("Failed:", ", ".join(failed),
              "\nRetry with: python src/download_category_images.py "
              f"--only {','.join(failed)}")


if __name__ == "__main__":
    main()
