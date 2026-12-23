import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

manifest_path = ROOT / "data" / "processed" / "soundsense_fsd50k_combined_manifest.csv"
vocab_matches = list((ROOT / "data" / "raw" / "FSD50K").rglob("vocabulary.csv"))

print("========== FSD50K LABEL LINK INSPECTION ==========")

if not manifest_path.exists():
    raise FileNotFoundError(manifest_path)

if not vocab_matches:
    raise FileNotFoundError("Could not find vocabulary.csv")

vocab_path = vocab_matches[0]

print("\n========== MANIFEST ==========")
print("File:", manifest_path)

with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    print("Columns:", reader.fieldnames)

    samples = []
    for row in reader:
        if len(samples) < 5:
            samples.append(row)

    for i, row in enumerate(samples, 1):
        print(f"\nSample {i}:")
        for key, value in row.items():
            print(f"  {key}: {value}")

print("\n========== VOCABULARY ==========")
print("File:", vocab_path)

with vocab_path.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    print("Columns:", reader.fieldnames)

    vocab_rows = list(reader)
    print("Total vocabulary rows:", len(vocab_rows))

    for row in vocab_rows[:8]:
        print(row)

print("\n========== SAMPLE LABEL LOOKUP ==========")

if samples:
    labels_text = samples[0].get("original_labels", "")
    labels = [x.strip() for x in labels_text.split(",") if x.strip()]

    with vocab_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for label in labels:
        for vocab_row in rows:
            if label in vocab_row.values():
                print("Label:", label)
                print("Vocabulary record:", vocab_row)

print("\n========== INSPECTION COMPLETED ==========")
