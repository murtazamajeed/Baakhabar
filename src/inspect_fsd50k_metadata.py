
import csv
from pathlib import Path
from collections import Counter, defaultdict


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

FSD_ROOT = ROOT / "data" / "raw" / "FSD50K"

GROUND_TRUTH = FSD_ROOT / "FSD50K.ground_truth"

VOCABULARY_FILE = GROUND_TRUTH / "vocabulary.csv"
DEV_FILE = GROUND_TRUTH / "dev.csv"
EVAL_FILE = GROUND_TRUTH / "eval.csv"

OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "fsd50k_class_distribution.csv"


# ==========================================
# 2. LOAD VOCABULARY
# ==========================================

def load_vocabulary():

    vocabulary = {}

    with open(
        VOCABULARY_FILE,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.reader(file)

        for row in reader:

            if len(row) < 3:
                continue

            try:
                class_id = int(row[0])
            except ValueError:
                continue

            class_name = row[1].strip()
            mid = row[2].strip()

            if class_id in vocabulary:
                raise ValueError(
                    f"Duplicate class ID: {class_id}"
                )

            vocabulary[class_id] = {
                "name": class_name,
                "mid": mid
            }

    if len(vocabulary) != 200:
        raise ValueError(
            f"Expected 200 categories, found {len(vocabulary)}"
        )

    return vocabulary


# ==========================================
# 3. ANALYZE GROUND-TRUTH CSV
# ==========================================

def analyze_annotations(file_path, split_name, vocabulary_names):

    counts = Counter()
    train_counts = Counter()
    val_counts = Counter()

    total_clips = 0
    unique_clips = set()
    unknown_labels = Counter()

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    with open(
        file_path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required = {"fname", "labels"}

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Unexpected columns in {file_path.name}: "
                f"{reader.fieldnames}"
            )

        for row in reader:

            fname = row["fname"].strip()

            if not fname:
                continue

            if fname in unique_clips:
                raise ValueError(
                    f"Duplicate clip ID in {file_path.name}: {fname}"
                )

            unique_clips.add(fname)
            total_clips += 1

            # FSD50K labels are comma-separated
            labels = {
                label.strip()
                for label in row["labels"].split(",")
                if label.strip()
            }

            for label in labels:

                if label not in vocabulary_names:
                    unknown_labels[label] += 1
                    continue

                counts[label] += 1

                if split_name == "dev":

                    split_value = row.get("split", "").strip().lower()

                    if split_value == "train":
                        train_counts[label] += 1

                    elif split_value in {"val", "validation"}:
                        val_counts[label] += 1

    return {
        "total_clips": total_clips,
        "unique_clips": unique_clips,
        "counts": counts,
        "train_counts": train_counts,
        "val_counts": val_counts,
        "unknown_labels": unknown_labels
    }


# ==========================================
# 4. MAIN ANALYSIS
# ==========================================

def main():

    print("========== FSD50K METADATA ANALYSIS ==========")

    for path in [VOCABULARY_FILE, DEV_FILE, EVAL_FILE]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    print("\nLoading vocabulary...")

    vocabulary = load_vocabulary()

    vocabulary_names = {
        item["name"]
        for item in vocabulary.values()
    }

    print("Vocabulary categories:", len(vocabulary))

    print("\nAnalyzing development dataset...")

    dev = analyze_annotations(
        DEV_FILE,
        "dev",
        vocabulary_names
    )

    print("\nAnalyzing evaluation dataset...")

    evaluation = analyze_annotations(
        EVAL_FILE,
        "eval",
        vocabulary_names
    )

    # Check overlapping clip IDs
    overlap = (
        dev["unique_clips"] &
        evaluation["unique_clips"]
    )

    # ======================================
    # 5. SUMMARY
    # ======================================

    print("\n========== DATASET SUMMARY ==========")

    print("Total categories:", len(vocabulary))

    print("Development recordings:", dev["total_clips"])
    print("Evaluation recordings:", evaluation["total_clips"])

    print(
        "Development train recordings:",
        sum(dev["train_counts"].values())
        if False else dev["total_clips"]
    )

    print(
        "Unique development clips:",
        len(dev["unique_clips"])
    )

    print(
        "Unique evaluation clips:",
        len(evaluation["unique_clips"])
    )

    print("Development/evaluation overlap:", len(overlap))

    # ======================================
    # 6. CATEGORY DISTRIBUTION
    # ======================================

    print("\n========== CATEGORY COUNTS ==========")

    output_rows = []

    for class_id in sorted(vocabulary):

        item = vocabulary[class_id]

        name = item["name"]

        dev_count = dev["counts"][name]
        eval_count = evaluation["counts"][name]

        train_count = dev["train_counts"][name]
        val_count = dev["val_counts"][name]

        output_rows.append({
            "class_id": class_id,
            "class_name": name,
            "mid": item["mid"],
            "dev_total": dev_count,
            "dev_train": train_count,
            "dev_validation": val_count,
            "eval_total": eval_count
        })

        print(
            f"{name:<45} "
            f"Dev: {dev_count:<6} "
            f"Train: {train_count:<6} "
            f"Val: {val_count:<6} "
            f"Eval: {eval_count}"
        )

    # ======================================
    # 7. UNKNOWN LABEL CHECK
    # ======================================

    unknown = (
        dev["unknown_labels"] +
        evaluation["unknown_labels"]
    )

    print("\n========== LABEL VALIDATION ==========")

    print("Unknown development labels:",
          sum(dev["unknown_labels"].values()))

    print("Unknown evaluation labels:",
          sum(evaluation["unknown_labels"].values()))

    print("Overlapping clips:", len(overlap))

    # ======================================
    # 8. SAVE RESULTS
    # ======================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "class_id",
                "class_name",
                "mid",
                "dev_total",
                "dev_train",
                "dev_validation",
                "eval_total"
            ]
        )

        writer.writeheader()
        writer.writerows(output_rows)

    print("\n========== SAVED FILE ==========")

    print("Category report:", OUTPUT_FILE)

    print("\nFSD50K METADATA ANALYSIS COMPLETED!")


if __name__ == "__main__":
    main()
