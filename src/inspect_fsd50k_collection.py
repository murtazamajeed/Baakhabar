
import csv
from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

FSD_ROOT = ROOT / "data" / "raw" / "FSD50K"

OUTPUT_DIR = ROOT / "data" / "processed"


# ==========================================
# 2. LOCATE COLLECTION FILES
# ==========================================

def find_file(filename):

    matches = list(FSD_ROOT.rglob(filename))

    if len(matches) == 0:
        raise FileNotFoundError(
            f"Could not find {filename}"
        )

    if len(matches) > 1:
        raise ValueError(
            f"Multiple copies found for {filename}: {matches}"
        )

    return matches[0]


# ==========================================
# 3. READ CSV ROWS
# ==========================================

def read_rows(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.reader(file))


def display_rows(rows, limit=8):

    for row in rows[:limit]:

        formatted = [
            str(value)[:180]
            for value in row
        ]

        print(formatted)

    if len(rows) > limit:
        print(f"... {len(rows) - limit} additional rows")


# ==========================================
# 4. INSPECT VOCABULARY
# ==========================================

def inspect_vocabulary(rows):

    print("\n========== COLLECTION VOCABULARY ==========")

    print("Total vocabulary rows:", len(rows))

    keywords = {
        "brushing_teeth": [
            "toothbrush", "brushing"
        ],
        "can_opening": [
            "can opener", "can_opening"
        ],
        "chainsaw": [
            "chainsaw"
        ],
        "clock_alarm": [
            "alarm"
        ],
        "clock_tick": [
            "clock", "tick", "ticking"
        ],
        "cow": [
            "cow", "moo"
        ],
        "crackling_fire": [
            "crackling", "fire"
        ],
        "crickets": [
            "cricket"
        ],
        "crying_baby": [
            "baby", "crying"
        ],
        "door_wood_creaks": [
            "door", "creak"
        ],
        "door_wood_knock": [
            "door", "knock"
        ],
        "drinking_sipping": [
            "drinking", "sipping"
        ],
        "hand_saw": [
            "hand_saw", "hand saw", "sawing"
        ],
        "helicopter": [
            "helicopter"
        ],
        "hen": [
            "hen", "chicken", "fowl"
        ],
        "mouse_click": [
            "mouse_click", "mouse click"
        ],
        "pig": [
            "pig"
        ],
        "rooster": [
            "rooster", "chicken"
        ],
        "sheep": [
            "sheep"
        ],
        "snoring": [
            "snoring"
        ],
        "vacuum_cleaner": [
            "vacuum"
        ],
        "washing_machine": [
            "washing_machine", "washing machine"
        ],
    }

    vocabulary = []

    for row in rows:

        if len(row) < 2:
            continue

        if row[0].strip().isdigit():
            label = row[1].strip()
        else:
            label = row[0].strip()

        if label.lower() in {
            "label", "class", "class_name", "class_name_fsd50k"
        }:
            continue

        if label:
            vocabulary.append(label)

    normalized = {
        label.lower().replace("_", " "): label
        for label in vocabulary
    }

    print("Unique vocabulary labels:", len(set(vocabulary)))

    print("\n========== POSSIBLE MISSING CATEGORY MATCHES ==========")

    for category, terms in keywords.items():

        matches = []

        for label in vocabulary:

            searchable = label.lower().replace("_", " ")

            if any(term.lower().replace("_", " ") in searchable
                   for term in terms):

                matches.append(label)

        matches = sorted(set(matches))

        print(f"\n{category}:")

        if matches:
            for match in matches:
                print("  ", match)
        else:
            print("   No obvious match found")


# ==========================================
# 5. MAIN PROGRAM
# ==========================================

def main():

    print("========== FSD50K COLLECTION INSPECTION ==========")

    collection_path = find_file("collection_dev.csv")

    vocabulary_path = find_file(
        "vocabulary_collection_dev.csv"
    )

    print("\nCollection file:")
    print(collection_path)

    print("\nCollection vocabulary file:")
    print(vocabulary_path)

    collection_rows = read_rows(collection_path)

    vocabulary_rows = read_rows(vocabulary_path)

    # Inspect collection CSV structure
    print("\n========== COLLECTION CSV STRUCTURE ==========")

    print("Total CSV rows:", len(collection_rows))

    print("\nFirst 8 rows:")

    display_rows(collection_rows, 8)

    # Inspect vocabulary structure
    print("\n========== VOCABULARY CSV STRUCTURE ==========")

    display_rows(vocabulary_rows, 12)

    # Search for missing-category labels
    inspect_vocabulary(vocabulary_rows)

    print("\n========== INSPECTION COMPLETED ==========")


if __name__ == "__main__":
    main()
