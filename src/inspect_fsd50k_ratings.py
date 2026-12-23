
import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RATINGS_FILE = (
    ROOT / "data" / "raw" / "FSD50K" /
    "FSD50K.metadata" / "pp_pnp_ratings_FSD50K.json"
)

MANIFEST_FILE = (
    ROOT / "data" / "processed" /
    "soundsense_fsd50k_combined_manifest.csv"
)


def main():

    print("========== FSD50K ANNOTATION RATINGS INSPECTION ==========")

    if not RATINGS_FILE.exists():
        raise FileNotFoundError(RATINGS_FILE)

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(MANIFEST_FILE)

    # Load ratings
    with RATINGS_FILE.open("r", encoding="utf-8") as file:
        ratings = json.load(file)

    print("\n========== RATINGS STRUCTURE ==========")
    print("Root data type:", type(ratings).__name__)

    if isinstance(ratings, dict):
        print("Top-level entries:", len(ratings))
        print("First five keys:", list(ratings.keys())[:5])

        # Inspect representative entries
        print("\n========== SAMPLE RATING RECORDS ==========")

        for key in list(ratings.keys())[:3]:

            record = ratings[key]

            print(f"\nRecording ID: {key}")
            print("Record type:", type(record).__name__)

            if isinstance(record, dict):
                print("Record keys:", list(record.keys())[:15])

            print(
                "Record sample:",
                json.dumps(record, ensure_ascii=False)[:2000]
            )

    elif isinstance(ratings, list):

        print("Number of rating records:", len(ratings))

        for record in ratings[:3]:
            print(
                json.dumps(record, ensure_ascii=False)[:2000]
            )

    else:
        raise ValueError("Unexpected ratings file structure.")

    # Load combined manifest
    with MANIFEST_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        manifest = list(csv.DictReader(file))

    print("\n========== MANIFEST COVERAGE ==========")
    print("Combined recordings:", len(manifest))

    if isinstance(ratings, dict):

        rating_ids = {str(key) for key in ratings.keys()}

        manifest_ids = {
            str(row["clip_id"]).strip()
            for row in manifest
        }

        matched = manifest_ids.intersection(rating_ids)

        print("Unique manifest IDs:", len(manifest_ids))
        print("IDs found in ratings:", len(matched))
        print("IDs without rating records:", len(manifest_ids - matched))

        print("\n========== SAMPLE MATCHED RECORDINGS ==========")

        shown = 0

        for row in manifest:

            clip_id = str(row["clip_id"]).strip()

            if clip_id in rating_ids:

                print("\nClip ID:", clip_id)
                print("Category:", row["category"])
                print("Original labels:", row["original_labels"])
                print("Source:", row["source_dataset"])

                print(
                    "Rating record:",
                    json.dumps(
                        ratings[clip_id],
                        ensure_ascii=False
                    )[:1200]
                )

                shown += 1

                if shown >= 3:
                    break

    print("\n========== INSPECTION COMPLETED ==========")


if __name__ == "__main__":
    main()
