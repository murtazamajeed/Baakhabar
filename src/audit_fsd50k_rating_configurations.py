import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "fsd50k_label_quality_details.csv"
OUTPUT = ROOT / "data" / "processed" / "fsd50k_rating_configuration_audit.csv"
SUMMARY = ROOT / "data" / "processed" / "fsd50k_rating_configuration_summary.csv"


def classify(pp, pnp, uncertain, np):
    if pp >= 2:
        return "AGREEMENT_PP"
    if pnp >= 2:
        return "AGREEMENT_PNP"
    if pp == 1 and pnp == 1 and uncertain == 0 and np == 0:
        return "PRESENT_AGREEMENT"
    if pp == 1 and pnp == 0 and uncertain == 0 and np == 0:
        return "SINGLE_PP"
    if pnp == 1 and pp == 0 and uncertain == 0 and np == 0:
        return "SINGLE_PNP"
    return "REVIEW_UNRESOLVED"


if not INPUT.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT}")

audit_rows = []
status_counts = Counter()
config_counts = Counter()
group_counts = Counter()
missing_details = 0

with INPUT.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        raw_details = row.get("rating_details", "") or "[]"

        try:
            details = json.loads(raw_details)
        except json.JSONDecodeError:
            details = []

        if not isinstance(details, list) or not details:
            missing_details += 1
            continue

        for detail in details:
            if not isinstance(detail, dict):
                continue

            pp = int(detail.get("pp", 0) or 0)
            pnp = int(detail.get("pnp", 0) or 0)
            uncertain = int(detail.get("uncertain", 0) or 0)
            np = int(detail.get("np", 0) or 0)

            status = classify(pp, pnp, uncertain, np)

            category = row.get("category", "")
            split = row.get("split", "")

            audit_rows.append({
                "clip_id": row.get("clip_id", ""),
                "category": category,
                "split": split,
                "label": detail.get("label", detail.get("original_label", "")),
                "mid": detail.get("mid", ""),
                "pp": pp,
                "pnp": pnp,
                "uncertain": uncertain,
                "np": np,
                "configuration": f"PP={pp};PNP={pnp};U={uncertain};NP={np}",
                "status": status
            })

            status_counts[status] += 1
            config_counts[(pp, pnp, uncertain, np)] += 1
            group_counts[(category, split, status)] += 1


fieldnames = [
    "clip_id", "category", "split", "label", "mid",
    "pp", "pnp", "uncertain", "np", "configuration", "status"
]

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(audit_rows)

with SUMMARY.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["category", "split", "status", "count"])

    for (category, split, status), count in sorted(group_counts.items()):
        writer.writerow([category, split, status, count])


print("========== RATING CONFIGURATION AUDIT ==========")
print(f"Label-rating records audited: {len(audit_rows)}")
print(f"Manifest rows without usable rating details: {missing_details}")

print("\n========== OVERALL RATING STATUS ==========")
for status, count in sorted(status_counts.items()):
    print(f"{status:22}: {count}")

print("\n========== MOST COMMON VOTE CONFIGURATIONS ==========")
for config, count in config_counts.most_common(15):
    pp, pnp, uncertain, np = config
    print(
        f"PP={pp}, PNP={pnp}, U={uncertain}, NP={np}"
        f" : {count}"
    )

print("\nSaved detailed audit:")
print(OUTPUT)
print("\nSaved category summary:")
print(SUMMARY)
print("\nRATING CONFIGURATION AUDIT COMPLETED!")
