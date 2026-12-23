from pathlib import Path
import soundfile as sf
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "outputs" / "fsd_augmented_v1" / "targeted_audio_review"

MANIFEST = OUT / "targeted_audio_review_manifest.csv"
AUDIO_DIR = OUT / "audio"

VALIDATION = OUT / "targeted_audio_review_validation.csv"
REVIEW_SHEET = OUT / "targeted_audio_review_sheet.csv"
REPORT = OUT / "targeted_audio_review_report.txt"


def main():

    print("=" * 65)
    print("SOUNDSENSE AI - AUDIO VALIDATION AND REVIEW PREPARATION")
    print("=" * 65)

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    df = pd.read_csv(MANIFEST, keep_default_na=False)

    required = [
        "domain",
        "filename",
        "actual_category",
        "predicted_category",
        "review_reason",
        "review_audio_path",
        "audio_resolution"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing manifest columns: {missing}")

    print("\n[1] LOADING REVIEW MANIFEST")
    print("Selected files:", len(df))

    validation_rows = []

    print("\n[2] VALIDATING WAV FILES")

    for _, row in df.iterrows():

        path = Path(row["review_audio_path"])

        status = "READ_ERROR"
        duration = None
        sample_rate = None
        channels = None
        subtype = None

        if row["audio_resolution"] != "COPIED":
            status = "COPY_FAILED"

        elif not path.is_file():
            status = "FILE_MISSING"

        else:
            try:
                info = sf.info(str(path))

                audio, sr = sf.read(
                    str(path),
                    dtype="float32",
                    always_2d=True
                )

                if audio.size == 0:
                    status = "EMPTY_AUDIO"

                elif not np.isfinite(audio).all():
                    status = "INVALID_AUDIO"

                else:
                    status = "PASS"

                duration = round(info.duration, 3)
                sample_rate = sr
                channels = audio.shape[1]
                subtype = info.subtype

            except Exception as error:
                status = "READ_ERROR"

        validation_rows.append({
            "domain": row["domain"],
            "filename": row["filename"],
            "actual_category": row["actual_category"],
            "predicted_category": row["predicted_category"],
            "audio_validation": status,
            "duration_seconds": duration,
            "sample_rate": sample_rate,
            "channels": channels,
            "subtype": subtype,
            "audio_path": str(path)
        })

    validation = pd.DataFrame(validation_rows)

    validation.to_csv(
        VALIDATION,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== VALIDATION RESULTS ==========")

    print(
        validation["audio_validation"]
        .value_counts()
        .to_string()
    )

    print("\n========== SAMPLE RATE DISTRIBUTION ==========")

    print(
        validation[
            validation["audio_validation"] == "PASS"
        ]["sample_rate"]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------
    # HUMAN REVIEW SHEET
    # --------------------------------------------------

    print("\n[3] PREPARING HUMAN REVIEW SHEET")

    review = df.copy()

    review["review_id"] = [
        f"SR-{i:03d}"
        for i in range(1, len(review) + 1)
    ]

    review = review.merge(
        validation[
            [
                "filename",
                "audio_validation",
                "duration_seconds",
                "sample_rate",
                "channels"
            ]
        ],
        on="filename",
        how="left",
        validate="many_to_one"
    )

    review["review_priority"] = review["review_reason"].apply(
        lambda x: (
            "HIGH"
            if "TOP_CONFUSION" in str(x)
            else "NORMAL"
        )
    )

    # Manual fields: fill these after listening.
    review["listened"] = ""
    review["heard_sound"] = ""
    review["label_correct"] = ""
    review["confirmed_category"] = ""
    review["audio_quality"] = ""
    review["review_decision"] = ""
    review["notes"] = ""

    review.to_csv(
        REVIEW_SHEET,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------
    # REPORT
    # --------------------------------------------------

    passed = int(
        (validation["audio_validation"] == "PASS").sum()
    )

    failed = len(validation) - passed

    report = [
        "SOUNDSENSE AI - TARGETED AUDIO REVIEW REPORT",
        "=" * 65,
        f"Selected audio files: {len(df)}",
        f"Readable WAV files: {passed}",
        f"Files needing attention: {failed}",
        "",
        "Dataset distribution:",
        df["domain"].value_counts().to_string(),
        "",
        "Audio validation:",
        validation["audio_validation"].value_counts().to_string(),
        "",
        "Sample rate distribution:",
        validation["sample_rate"].value_counts().to_string(),
        "",
        "Next action: Human listening and label verification.",
        "No dataset labels or trained models were modified.",
        "",
        f"Validation CSV: {VALIDATION}",
        f"Human review sheet: {REVIEW_SHEET}"
    ]

    REPORT.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n========== FINAL RESULTS ==========")
    print("Readable files:", passed)
    print("Files needing attention:", failed)

    print("\nSaved:")
    print(VALIDATION)
    print(REVIEW_SHEET)
    print(REPORT)

    print("\nAUDIO REVIEW PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
