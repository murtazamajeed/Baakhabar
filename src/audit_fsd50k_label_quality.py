
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = (
    ROOT / "data" / "processed" /
    "soundsense_fsd50k_combined_manifest.csv"
)

RATINGS_FILE = (
    ROOT / "data" / "raw" / "FSD50K" /
    "FSD50K.metadata" / "pp_pnp_ratings_FSD50K.json"
)

VOCAB_FILES = [
    ROOT / "data" / "raw" / "FSD50K" /
    "FSD50K.ground_truth" / "vocabulary.csv",

    ROOT / "data" / "raw" / "FSD50K" /
    "FSD50K.metadata" / "collection" /
    "vocabulary_collection_dev.csv",
]

OUTPUT = ROOT / "data" / "processed"
REPORT = ROOT / "outputs"

# Exact original labels associated with each target category.
TARGET_LABELS = {
    "airplane": ["Fixed-wing_aircraft_and_airplane"],
    "breathing": ["Breathing"],
    "brushing_teeth": ["Toothbrush", "Electric_toothbrush"],
    "car_horn": ["Vehicle_horn_and_car_horn_and_honking"],
    "cat": ["Cat", "Meow"],
    "chirping_birds": [
        "Bird_vocalization_and_bird_call_and_bird_song",
        "Chirp_and_tweet"
    ],
    "church_bells": ["Church_bell"],
    "clapping": ["Clapping", "Applause"],
    "clock_alarm": ["Alarm_clock"],
    "coughing": ["Cough"],
    "cow": ["Moo"],
    "crickets": ["Cricket"],
    "crow": ["Crow"],
    "crying_baby": ["Baby_cry_and_infant_cry"],
    "dog": ["Dog", "Bark"],
    "engine": ["Engine"],
    "fireworks": ["Fireworks"],
    "footsteps": ["Walk_and_footsteps"],
    "frog": ["Frog"],
    "glass_breaking": ["Shatter"],
    "helicopter": ["Helicopter"],
    "insects": ["Insect"],
    "keyboard_typing": ["Computer_keyboard", "Typing"],
    "laughing": [
        "Laughter", "Giggle", "Chuckle_and_chortle"
    ],
    "pig": ["Pig"],
    "pouring_water": ["Pour"],
    "rain": ["Rain"],
    "rooster": ["Crowing_and_cock-a-doodle-doo"],
    "sea_waves": ["Waves_and_surf", "Ocean"],
    "sheep": ["Sheep"],
    "siren": ["Siren"],
    "sneezing": ["Sneeze"],
    "snoring": ["Snoring"],
    "thunderstorm": ["Thunderstorm"],
    "toilet_flush": ["Toilet_flush"],
    "train": ["Train"],
    "vacuum_cleaner": ["Vacuum_cleaner"],
    "water_drops": ["Drip"],
    "wind": ["Wind"],
}


def load_vocabulary():

    vocabulary = defaultdict(set)

    for path in VOCAB_FILES:

        if not path.exists():
            raise FileNotFoundError(path)

        with path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:

            reader = csv.reader(file)

            for row in reader:

                if len(row) < 3:
                    continue

                # These files have NO HEADER.
                if not row[0].strip().isdigit():
                    continue

                label = row[1].strip()
                mid = row[2].strip()

                if label and mid:
                    vocabulary[label].add(mid)

    return vocabulary


def classify_ratings(values):

    pp = values.count(1.0)
    pnp = values.count(0.5)
    uncertain = values.count(0.0)
    np = values.count(-1.0)

    if pp >= 2:
        status = "STRONG_PP"

    elif pp >= 1 and pnp >= 1:
        status = "MIXED_PRESENT"

    elif pnp >= 2:
        status = "STRONG_PNP"

    elif pp == 1:
        status = "SINGLE_PP"

    elif pnp == 1:
        status = "SINGLE_PNP"

    elif uncertain:
        status = "UNCERTAIN"

    elif np:
        status = "NOT_PRESENT"

    else:
        status = "NO_RATING"

    return {
        "status": status,
        "pp": pp,
        "pnp": pnp,
        "uncertain": uncertain,
        "np": np,
    }


def get_clip_status(label_results):

    statuses = [
        result["status"]
        for result in label_results
    ]

    priority = [
        "STRONG_PP",
        "MIXED_PRESENT",
        "STRONG_PNP",
        "SINGLE_PP",
        "SINGLE_PNP",
        "UNCERTAIN",
        "NOT_PRESENT",
    ]

    for status in priority:
        if status in statuses:
            return status

    return "NO_RATING"


def main():

    print("========== FSD50K LABEL QUALITY AUDIT ==========")

    if not MANIFEST.exists() or not RATINGS_FILE.exists():
        raise FileNotFoundError("Required manifest or ratings file missing.")

    vocabulary = load_vocabulary()

    print("\nVocabulary labels loaded:", len(vocabulary))

    with RATINGS_FILE.open("r", encoding="utf-8") as file:
        ratings = json.load(file)

    with MANIFEST.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        manifest = list(csv.DictReader(file))

    print("Rating records loaded:", len(ratings))
    print("Manifest recordings:", len(manifest))

    detailed_rows = []
    summary = defaultdict(Counter)

    for row in manifest:

        clip_id = str(row["clip_id"]).strip()
        category = row["category"]
        split = row["split"]

        original_labels = {
            label.strip()
            for label in row["original_labels"].split(",")
            if label.strip()
        }

        target_labels = TARGET_LABELS.get(category, [])

        matched_labels = [
            label for label in target_labels
            if label in original_labels
        ]

        clip_ratings = ratings.get(clip_id, {})

        label_results = []
        rating_details = []

        missing_mid = 0
        ambiguous_mid = 0

        for label in matched_labels:

            mids = vocabulary.get(label, set())

            if len(mids) == 0:
                missing_mid += 1
                continue

            if len(mids) > 1:
                ambiguous_mid += 1
                continue

            mid = next(iter(mids))

            values = clip_ratings.get(mid)

            if values is None:
                continue

            classification = classify_ratings(values)

            label_results.append(classification)

            rating_details.append({
                "label": label,
                "mid": mid,
                "ratings": values,
                **classification,
            })

        if not matched_labels:
            status = "NO_TARGET_LABEL_MATCH"

        elif not label_results:
            status = (
                "VOCAB_MAPPING_PROBLEM"
                if missing_mid or ambiguous_mid
                else "NO_TARGET_RATING"
            )

        else:
            status = get_clip_status(label_results)

        summary[(category, split)][status] += 1

        detailed_rows.append({
            "clip_id": clip_id,
            "category": category,
            "split": split,
            "source_dataset": row["source_dataset"],
            "matching_labels": ",".join(matched_labels),
            "matched_mids": ";".join(
                detail["mid"] for detail in rating_details
            ),
            "rating_status": status,
            "rating_details": json.dumps(rating_details),
            "missing_mid_count": missing_mid,
            "ambiguous_mid_count": ambiguous_mid,
        })

    # Save detailed per-recording audit.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    detail_file = OUTPUT / "fsd50k_label_quality_details.csv"

    detail_columns = list(detailed_rows[0].keys())

    with detail_file.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=detail_columns
        )

        writer.writeheader()
        writer.writerows(detailed_rows)

    # Save per-category summary.
    summary_file = OUTPUT / "fsd50k_label_quality_summary.csv"

    summary_columns = [
        "category", "split", "total",
        "STRONG_PP", "MIXED_PRESENT", "STRONG_PNP",
        "SINGLE_PP", "SINGLE_PNP", "UNCERTAIN",
        "NOT_PRESENT", "NO_RATING",
        "NO_TARGET_LABEL_MATCH", "NO_TARGET_RATING",
        "VOCAB_MAPPING_PROBLEM",
    ]

    summary_rows = []

    print("\n========== RATING QUALITY BY CATEGORY ==========")

    for category, split in sorted(summary):

        counts = summary[(category, split)]

        record = {
            "category": category,
            "split": split,
            "total": sum(counts.values()),
        }

        for status in summary_columns[3:]:
            record[status] = counts[status]

        summary_rows.append(record)

        print(
            f"{category:<22} {split:<12} "
            f"Total: {record['total']:<5} "
            f"Strong PP: {counts['STRONG_PP']:<5} "
            f"Mixed: {counts['MIXED_PRESENT']:<5} "
            f"PNP: {counts['STRONG_PNP']:<5} "
            f"No rating: {counts['NO_RATING']}"
        )

    with summary_file.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary_columns
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    overall = Counter(
        row["rating_status"]
        for row in detailed_rows
    )

    print("\n========== OVERALL RATING SUMMARY ==========")

    print("Total recordings:", len(detailed_rows))

    for status, count in overall.most_common():
        print(f"{status:<25}: {count}")

    print("\nSaved files:")
    print(detail_file)
    print(summary_file)

    print("\nLABEL QUALITY AUDIT COMPLETED!")


if __name__ == "__main__":
    main()
