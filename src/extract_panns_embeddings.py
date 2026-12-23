"""
SoundSense AI - extract pretrained PANNs CNN14 embeddings (2048-D).

For every clip in the existing experiment CSVs (same rows, same order):
    data/processed/experiments/fsd_augmented_v1/combined_train.csv
    data/processed/experiments/fsd_augmented_v1/esc50_fold5_test.csv
    data/processed/experiments/fsd_augmented_v1/fsd50k_validation.csv

Output (new folder, original data untouched):
    data/processed/embeddings/panns_cnn14_<split>.npz
        embeddings : float16 array (n_clips, 2048)
        filenames, categories, domains : string arrays (row order = CSV)

The script saves progress every 200 clips, so if it stops (Ctrl+C,
power cut) just run it again and it continues where it left off.

Requires the CNN14 checkpoint and label file in %USERPROFILE%\\panns_data
(panns_inference tries to download them with `wget`, which Windows does
not have, so download them once by hand; see README).

Usage:
    python src/extract_panns_embeddings.py
    python src/extract_panns_embeddings.py --limit 20     # quick test
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "data" / "processed" / "experiments" / "fsd_augmented_v1"
OUT_DIR = ROOT / "data" / "processed" / "embeddings"
ESC_AUDIO_DIR = ROOT / "data" / "raw" / "ESC-50-master" / "audio"
FSD_MANIFESTS = [
    ROOT / "data" / "processed" / "fsd50k_core_pp_train.csv",
    ROOT / "data" / "processed" / "fsd50k_core_pp_val.csv",
]
SPLITS = {
    "train": EXP_DIR / "combined_train.csv",
    "esc50_test": EXP_DIR / "esc50_fold5_test.csv",
    "fsd50k_val": EXP_DIR / "fsd50k_validation.csv",
}

PANNS_DIR = Path.home() / "panns_data"
CHECKPOINT = PANNS_DIR / "Cnn14_mAP=0.431.pth"
LABELS_CSV = PANNS_DIR / "class_labels_indices.csv"

PANNS_SR = 32000
MIN_SECONDS = 1.0          # very short clips are repeated up to 1 s
SAVE_EVERY = 200


def check_panns_files():
    problems = []
    if not LABELS_CSV.is_file():
        problems.append(f"Missing: {LABELS_CSV}")
    if not CHECKPOINT.is_file() or CHECKPOINT.stat().st_size < 3e8:
        problems.append(f"Missing or incomplete: {CHECKPOINT}")
    if problems:
        raise FileNotFoundError(
            "PANNs files not ready:\n  " + "\n  ".join(problems)
            + "\nDownload them first (see README, 'PANNs setup')."
        )


def build_fsd_path_lookup():
    frames = [pd.read_csv(p, usecols=["fname", "audio_path"])
              for p in FSD_MANIFESTS]
    m = pd.concat(frames).drop_duplicates("fname")
    return dict(zip(m["fname"].astype(str), m["audio_path"].astype(str)))


def resolve_audio_path(row, fsd_lookup):
    name = str(row["filename"])
    if str(row["source_dataset"]).upper().startswith("ESC"):
        return ESC_AUDIO_DIR / name
    rel = fsd_lookup.get(name)
    if rel is None:
        raise KeyError(f"No FSD50K manifest entry for {name}")
    return ROOT / rel


def load_for_panns(path):
    import librosa

    audio, _ = librosa.load(str(path), sr=PANNS_SR, mono=True)
    if audio.size == 0:
        raise ValueError(f"Empty audio: {path}")
    min_len = int(MIN_SECONDS * PANNS_SR)
    if audio.size < min_len:
        reps = int(np.ceil(min_len / audio.size))
        audio = np.tile(audio, reps)[:min_len]
    return audio.astype(np.float32)


def load_partial(out_path, n_rows):
    part = out_path.with_suffix(".partial.npz")
    if part.is_file():
        d = np.load(part)
        emb, done = d["embeddings"].astype(np.float32), d["done"]
        if emb.shape[0] == n_rows:
            return emb, done
    return np.zeros((n_rows, 2048), dtype=np.float32), np.zeros(n_rows, bool)


def save_partial(out_path, emb, done):
    tmp = out_path.with_suffix(".partial.tmp.npz")
    np.savez(tmp, embeddings=emb.astype(np.float16), done=done)
    os.replace(tmp, out_path.with_suffix(".partial.npz"))


def process_split(name, csv_path, tagger, fsd_lookup, limit):
    import torch

    out_path = OUT_DIR / f"panns_cnn14_{name}.npz"
    if out_path.is_file() and limit is None:
        print(f"[{name}] already done: {out_path.name}")
        return

    df = pd.read_csv(csv_path, usecols=["source_dataset", "filename",
                                        "category"])
    n = len(df) if limit is None else min(limit, len(df))
    emb, done = load_partial(out_path, len(df))
    todo = [i for i in range(n) if not done[i]]
    print(f"\n[{name}] {len(df)} clips, {int(done.sum())} already done, "
          f"{len(todo)} to process")

    start = time.time()
    for k, i in enumerate(todo, start=1):
        path = resolve_audio_path(df.iloc[i], fsd_lookup)
        audio = load_for_panns(path)
        with torch.no_grad():
            _, e = tagger.inference(audio[None, :])
        emb[i] = np.asarray(e, dtype=np.float32)[0]
        done[i] = True

        if k % SAVE_EVERY == 0 or k == len(todo):
            if limit is None:
                save_partial(out_path, emb, done)
            rate = (time.time() - start) / k
            left = rate * (len(todo) - k) / 60
            print(f"  {k}/{len(todo)}  ({rate:.2f} s/clip, "
                  f"~{left:.0f} min left)")

    if limit is not None:
        print(f"[{name}] test run OK. Embedding shape: {emb[0].shape}, "
              f"first values: {np.round(emb[0][:5], 3)}")
        return

    if not done.all() or not np.isfinite(emb).all():
        raise RuntimeError(f"[{name}] incomplete or invalid embeddings.")

    np.savez_compressed(
        out_path,
        embeddings=emb.astype(np.float16),
        filenames=df["filename"].to_numpy(dtype="U"),
        categories=df["category"].to_numpy(dtype="U"),
        domains=df["source_dataset"].to_numpy(dtype="U"),
    )
    out_path.with_suffix(".partial.npz").unlink(missing_ok=True)
    print(f"[{name}] saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N clips per split "
                             "(test run, nothing is saved).")
    args = parser.parse_args()

    check_panns_files()

    import torch
    from panns_inference import AudioTagging

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print("Loading PANNs CNN14 (CPU)...")
    tagger = AudioTagging(checkpoint_path=str(CHECKPOINT), device="cpu")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fsd_lookup = build_fsd_path_lookup()

    for name, csv_path in SPLITS.items():
        process_split(name, csv_path, tagger, fsd_lookup, args.limit)

    print("\nEMBEDDING EXTRACTION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
