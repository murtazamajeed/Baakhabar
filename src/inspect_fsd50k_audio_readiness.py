from pathlib import Path
import pandas as pd
import shutil

print("\n========== FSD50K AUDIO READINESS CHECK ==========")

manifest_files = [
    Path("data/processed/fsd50k_cc0_by_dev_train_candidates.csv"),
    Path("data/processed/fsd50k_cc0_by_dev_val_candidates.csv")
]

all_ids = set()
total_rows = 0

for file in manifest_files:
    print(f"\nChecking: {file}")

    if not file.exists():
        print("ERROR: Manifest not found.")
        continue

    df = pd.read_csv(file)
    total_rows += len(df)

    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    possible_id_columns = ["fname", "file_id", "clip_id", "filename", "id"]
    id_column = next(
        (column for column in possible_id_columns if column in df.columns),
        None
    )

    if id_column is None:
        print("WARNING: Could not identify the audio ID column.")
        print(df.head(3).to_string(index=False))
        continue

    ids = (
        df[id_column]
        .astype(str)
        .str.replace(".wav", "", regex=False)
        .str.strip()
    )

    all_ids.update(ids)
    print("ID column:", id_column)
    print("Unique IDs:", ids.nunique())
    print("Sample IDs:", ids.head(5).tolist())

print("\n========== MANIFEST SUMMARY ==========")
print("Total candidate rows:", total_rows)
print("Unique audio IDs:", len(all_ids))

audio_root = Path("data/raw/FSD50K")
audio_files = list(audio_root.rglob("*.wav")) if audio_root.exists() else []

available_ids = {file.stem for file in audio_files}
present_ids = all_ids.intersection(available_ids)
missing_ids = all_ids - available_ids

print("\n========== AUDIO FILE CHECK ==========")
print("Audio files found:", len(audio_files))
print("Selected clips already available:", len(present_ids))
print("Selected clips missing:", len(missing_ids))
print("Sample missing IDs:", sorted(missing_ids)[:10])

print("\n========== DRIVE SPACE ==========")
drive = Path.cwd().anchor
usage = shutil.disk_usage(drive)

print("Drive:", drive)
print(f"Total space: {usage.total / (1024**3):.2f} GB")
print(f"Free space:  {usage.free / (1024**3):.2f} GB")

print("\n========== CHECK COMPLETED ==========")
