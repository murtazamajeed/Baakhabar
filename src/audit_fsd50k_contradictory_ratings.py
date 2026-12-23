
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]

DETAILS = (
    ROOT / "data" / "processed" /
    "fsd50k_label_quality_details.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DETAIL = OUTPUT_DIR / "fsd50k_contradictory_ratings.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "fsd50k_contradictory_summary.csv"


def main():

    print("========== CONTRADICTORY RATINGS AUDIT ==========")

    with DETAILS.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    contradictory = []
    counts = defaultdict(Counter)

    for row in rows:

        details = json.loads(row["rating_details"])

        conflicts = []

        for detail in details:

            pp = int(detail.get("pp", 0))
            pnp = int(detail.get("pnp", 0))
            np = int(detail.get("np", 0))
            uncertain = int(detail.get("uncertain", 0))

            # Positive evidence and negative evidence
            # for the SAME ontology label.
            if np > 0 and (pp + pnp) > 0:

                conflicts.append({
                    "label": detail["label"],
                    "mid": detail["mid"],
                    "ratings": detail["ratings"],
                    "pp": pp,
                    "pnp": pnp,
                    "np": np,
                    "uncertain": uncertain,
                })

        if conflicts:

            category = row["category"]
            split = row["split"]

            counts[(category, split)]["contradictory"] += 1

            contradictory.append({
                "clip_id": row["clip_id"],
                "category": category,
                "split": split,
                "rating_status": row["rating_status"],
                "source_dataset": row["source_dataset"],
                "conflicting_labels": json.dumps(conflicts),
            })

    print("\n========== OVERALL RESULTS ==========")
    print("Total manifest recordings:", len(rows))
    print("Recordings with contradictory target ratings:", len(contradictory))

    print("\n========== CONTRADICTIONS BY CATEGORY ==========")

    for (category, split), values in sorted(counts.items()):

        print(
            f"{category:<22} "
            f"{split:<12} "
            f"{values['contradictory']}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    columns = [
        "clip_id",
        "category",
        "split",
        "rating_status",
        "source_dataset",
        "conflicting_labels",
    ]

    with OUTPUT_DETAIL.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(contradictory)

    summary = []

    for (category, split), values in sorted(counts.items()):

        summary.append({
            "category": category,
            "split": split,
            "contradictory_count": values["contradictory"],
        })

    with OUTPUT_SUMMARY.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category",
                "split",
                "contradictory_count",
            ]
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\nSaved detailed report:")
    print(OUTPUT_DETAIL)

    print("\nSaved summary:")
    print(OUTPUT_SUMMARY)

    print("\nCONTRADICTORY RATINGS AUDIT COMPLETED!")


if __name__ == "__main__":
    main()
