from pathlib import Path
from collections import defaultdict
import re
import shutil

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "outputs" / "fsd_augmented_v1"
ANALYSIS = BASE / "grouped_class_error_analysis"

ERRORS_FILE = ANALYSIS / "grouped_misclassified_audio_manifest.csv"
CONFUSIONS_FILE = ANALYSIS / "grouped_top_confusion_pairs.csv"
CLASSWISE_FILE = ANALYSIS / "grouped_classwise_report.csv"

MODEL = "tuned_domain_balanced"

OUT = BASE / "targeted_audio_review"
AUDIO_OUT = OUT / "audio"

OUT.mkdir(parents=True, exist_ok=True)
AUDIO_OUT.mkdir(parents=True, exist_ok=True)


def normalize_domain(value):
    value = str(value).strip().upper()

    if value.startswith("ESC50"):
        return "ESC50"

    if value.startswith("FSD50K"):
        return "FSD50K"

    raise ValueError(f"Unknown domain: {value}")


def safe_name(value):
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value))
    return value.strip("_")[:70] or "unknown"


def choose_spread_examples(frame, limit):
    """Prefer examples from different folds, then fill remaining slots."""
    if frame.empty:
        return frame

    frame = frame.sort_values(["fold", "row_index"])
    chosen_indices = []

    for _, fold_group in frame.groupby("fold", sort=True):
        if len(chosen_indices) >= limit:
            break
        chosen_indices.append(fold_group.index[0])

    for idx in frame.index:
        if len(chosen_indices) >= limit:
            break
        if idx not in chosen_indices:
            chosen_indices.append(idx)

    return frame.loc[chosen_indices].head(limit)


def path_score(path, domain):
    value = str(path).lower().replace("\\", "/")
    score = 0

    if domain == "ESC50":
        if "esc-50" in value or "esc50" in value:
            score += 10
        if "/audio/" in value:
            score += 5
    else:
        if "fsd50k" in value or "fsd_50k" in value:
            score += 10
        if "dev_audio" in value or "eval_audio" in value:
            score += 5

    return score


def resolve_audio(filename, domain, audio_index):
    basename = Path(str(filename)).name
    candidates = audio_index.get(basename.lower(), [])

    if not candidates:
        return None, "NOT_FOUND"

    if len(candidates) == 1:
        return candidates[0], "FOUND"

    scored = [(path_score(p, domain), p) for p in candidates]
    best_score = max(score for score, _ in scored)

    best = [p for score, p in scored if score == best_score]

    if best_score > 0 and len(best) == 1:
        return best[0], "FOUND"

    return None, "AMBIGUOUS"


def main():
    print("=" * 70)
    print("SOUNDSENSE AI - TARGETED AUDIO REVIEW PACK")
    print("=" * 70)

    for path in [ERRORS_FILE, CONFUSIONS_FILE, CLASSWISE_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)

    errors = pd.read_csv(ERRORS_FILE)
    confusions = pd.read_csv(CONFUSIONS_FILE)
    classwise = pd.read_csv(CLASSWISE_FILE)

    errors = errors[errors["model"] == MODEL].copy()
    confusions = confusions[confusions["model"] == MODEL].copy()
    classwise = classwise[classwise["model"] == MODEL].copy()

    errors["domain"] = errors["domain"].apply(normalize_domain)
    confusions["domain"] = confusions["domain"].apply(normalize_domain)
    classwise["domain"] = classwise["domain"].apply(normalize_domain)

    errors["row_index"] = errors["row_index"].astype(int)

    required = {
        "domain", "fold", "filename", "actual_category",
        "predicted_category", "row_index"
    }

    missing = required - set(errors.columns)
    if missing:
        raise ValueError(f"Missing error-manifest columns: {missing}")

    print("\n[1] SELECTING CONFUSION EXAMPLES")

    selected = {}

    def add_examples(frame, reason, limit):
        for _, row in frame.iterrows():
            key = (row["domain"], int(row["row_index"]))

            if key not in selected:
                item = row.to_dict()
                item["review_reason"] = reason
                selected[key] = item
            else:
                old = selected[key]
                reasons = old["review_reason"].split("; ")
                if reason not in reasons:
                    old["review_reason"] += "; " + reason

            if len(selected) >= 250:
                return

    for domain in ["ESC50", "FSD50K"]:
        top_pairs = (
            confusions[confusions["domain"] == domain]
            .sort_values("count", ascending=False)
            .head(10)
        )

        for _, pair in top_pairs.iterrows():
            candidates = errors[
                (errors["domain"] == domain)
                & (errors["actual_category"] == pair["actual_category"])
                & (errors["predicted_category"] == pair["predicted_category"])
            ]

            examples = choose_spread_examples(candidates, 3)

            reason = (
                f"TOP_CONFUSION: {pair['actual_category']} "
                f"predicted_as {pair['predicted_category']}"
            )

            add_examples(examples, reason, 3)

    print("Selected after top confusion pairs:", len(selected))

    print("\n[2] ADDING WEAK-CLASS EXAMPLES")

    for domain in ["ESC50", "FSD50K"]:
        weak = classwise[
            (classwise["domain"] == domain)
            & (classwise["support"] >= 20)
            & (classwise["status"].isin(["CRITICAL_WEAK", "WEAK"]))
        ].sort_values("f1_score", ascending=True).head(6)

        for _, cls in weak.iterrows():
            candidates = errors[
                (errors["domain"] == domain)
                & (errors["actual_category"] == cls["category"])
            ]

            examples = choose_spread_examples(candidates, 2)

            reason = (
                f"WEAK_CLASS: {cls['category']} "
                f"(F1={float(cls['f1_score']):.3f})"
            )

            add_examples(examples, reason, 2)

    review = pd.DataFrame(list(selected.values()))

    if review.empty:
        raise ValueError("No review examples were selected.")

    print("Total unique review examples:", len(review))

    print("\n[3] INDEXING WAV FILES")

    data_root = ROOT / "data"

    if not data_root.exists():
        raise FileNotFoundError(data_root)

    audio_files = [
        p for p in data_root.rglob("*")
        if p.is_file() and p.suffix.lower() == ".wav"
    ]

    audio_index = defaultdict(list)

    for path in audio_files:
        audio_index[path.name.lower()].append(path)

    print("WAV files indexed:", len(audio_files))
    print("Unique WAV filenames:", len(audio_index))

    print("\n[4] RESOLVING AND COPYING SELECTED AUDIO")

    manifest_rows = []
    unresolved_rows = []

    for _, row in review.iterrows():
        domain = row["domain"]
        filename = Path(str(row["filename"])).name

        source_path, status = resolve_audio(
            filename,
            domain,
            audio_index,
        )

        result = row.to_dict()
        result["audio_resolution"] = status
        result["original_audio_path"] = ""
        result["review_audio_path"] = ""

        if source_path is None:
            unresolved_rows.append(result)
            manifest_rows.append(result)
            continue

        result["original_audio_path"] = str(source_path)

        row_id = int(row["row_index"])
        actual = safe_name(row["actual_category"])
        predicted = safe_name(row["predicted_category"])

        copy_name = (
            f"{domain}__{actual}__to__{predicted}"
            f"__row{row_id}__{filename}"
        )

        destination = AUDIO_OUT / copy_name

        if not destination.exists():
            shutil.copy2(source_path, destination)

        result["review_audio_path"] = str(destination)
        result["audio_resolution"] = "COPIED"

        manifest_rows.append(result)

    manifest = pd.DataFrame(manifest_rows)
    unresolved = pd.DataFrame(unresolved_rows)

    manifest_path = OUT / "targeted_audio_review_manifest.csv"
    unresolved_path = OUT / "unresolved_audio_files.csv"

    manifest.to_csv(manifest_path, index=False)
    unresolved.to_csv(unresolved_path, index=False)

    copied = int((manifest["audio_resolution"] == "COPIED").sum())
    not_found = int((manifest["audio_resolution"] == "NOT_FOUND").sum())
    ambiguous = int((manifest["audio_resolution"] == "AMBIGUOUS").sum())

    print("\n[5] FINAL AUDIT")
    print("Selected examples:", len(manifest))
    print("Audio copied:", copied)
    print("Not found:", not_found)
    print("Ambiguous paths:", ambiguous)

    print("\nCopied examples by domain:")
    if copied:
        print(
            manifest[manifest["audio_resolution"] == "COPIED"]
            .groupby("domain")
            .size()
            .to_string()
        )

    print("\nSaved manifest:")
    print(manifest_path)

    print("\nSaved unresolved-file report:")
    print(unresolved_path)

    print("\nAudio review folder:")
    print(AUDIO_OUT)

    print("\nOriginal datasets and models were not modified.")

    if copied == 0:
        print("\nWARNING: No audio files were copied. Check the unresolved report.")


if __name__ == "__main__":
    main()
