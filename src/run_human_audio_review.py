import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

BASE = (
    ROOT / "outputs" / "fsd_augmented_v1"
    / "targeted_audio_review"
)

INPUT = BASE / "targeted_audio_review_sheet.csv"
OUTPUT = BASE / "targeted_audio_review_sheet_completed.csv"

TRAIN_FILE = (
    ROOT / "data" / "processed" / "experiments"
    / "fsd_augmented_v1" / "combined_train.csv"
)

FIELDS = [
    "listened",
    "heard_sound",
    "label_correct",
    "confirmed_category",
    "audio_quality",
    "review_decision",
    "notes",
]


def save(df):
    df.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )


def ask_choice(prompt, allowed):

    while True:
        value = input(prompt).strip().upper()

        if value == "Q":
            return "QUIT"

        if value in allowed:
            return value

        print("Invalid choice. Allowed:", ", ".join(sorted(allowed)))


def replay_audio(path):

    try:
        os.startfile(str(path))
    except OSError as error:
        print("Unable to open audio:", error)
        return "SKIP"

    while True:

        action = input(
            "\nAfter listening press ENTER. "
            "R=Replay, S=Skip, Q=Quit: "
        ).strip().upper()

        if action == "":
            return "CONTINUE"

        if action == "R":
            try:
                os.startfile(str(path))
            except OSError as error:
                print("Replay failed:", error)

        elif action == "S":
            return "SKIP"

        elif action == "Q":
            return "QUIT"

        else:
            print("Enter, R, S or Q only.")


def main():

    if os.name != "nt":
        raise RuntimeError("This reviewer requires Windows.")

    print("=" * 65)
    print("SOUNDSENSE AI - HUMAN AUDIO LABEL REVIEW")
    print("=" * 65)

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    df = pd.read_csv(INPUT, keep_default_na=False)

    training = pd.read_csv(TRAIN_FILE)

    required = {
        "review_id",
        "domain",
        "filename",
        "actual_category",
        "predicted_category",
        "review_audio_path",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df["review_id"].duplicated().any():
        raise ValueError("Duplicate review IDs found.")

    categories = sorted(
        training["category"].astype(str).str.strip().unique()
    )

    if len(categories) != 50:
        raise ValueError(f"Expected 50 categories, found {len(categories)}")

    for field in FIELDS + ["review_status"]:
        if field not in df.columns:
            df[field] = ""

    # Restore previously completed reviews.
    if OUTPUT.exists():

        previous = pd.read_csv(
            OUTPUT,
            keep_default_na=False
        )

        if previous["review_id"].duplicated().any():
            raise ValueError("Duplicate IDs in completed review file.")

        previous = previous.set_index("review_id")

        unknown = set(previous.index) - set(df["review_id"])

        if unknown:
            raise ValueError("Unknown review IDs in saved progress.")

        for idx, row in df.iterrows():

            review_id = row["review_id"]

            if review_id in previous.index:

                old = previous.loc[review_id]

                for field in FIELDS + ["review_status"]:
                    if field in old.index:
                        df.at[idx, field] = old[field]

    # Highest-priority confusion examples first.
    if "review_priority" in df.columns:

        df["_priority"] = (
            df["review_priority"]
            .map({"HIGH": 0, "NORMAL": 1})
            .fillna(2)
        )

        df = df.sort_values(
            ["_priority", "review_id"],
            kind="stable"
        ).drop(columns="_priority")

    reviewed = 0

    print("\nTotal recordings:", len(df))
    print(
        "Already completed:",
        int((df["review_status"] == "COMPLETED").sum())
    )

    print("\nINPUT GUIDE")
    print("Y = Original label is correct.")
    print("N = Original label is incorrect.")
    print("U = Cannot confidently identify.")
    print("G = Good audio quality.")
    print("U = Usable audio quality.")
    print("P = Poor audio quality.")
    print("Q = Quit at choice prompts.")
    print(":Q = Quit at text prompts.")

    print("\nNo separate review-decision question.")

    try:

        for idx, row in df.iterrows():

            if row["review_status"] == "COMPLETED":
                continue

            path = Path(row["review_audio_path"])

            if not path.is_file():
                print("\nMISSING AUDIO:", path)
                continue

            print("\n" + "=" * 65)
            print("REVIEW ID:", row["review_id"])
            print("=" * 65)

            print("Dataset:", row["domain"])
            print("Filename:", row["filename"])
            print("Original category:", row["actual_category"])
            print("Model prediction:", row["predicted_category"])
            print("Review reason:", row.get("review_reason", ""))

            print("\nOpening audio...")
            action = replay_audio(path)

            if action == "QUIT":
                break

            if action == "SKIP":
                continue

            # Actual audible sound.
            while True:

                heard = input(
                    "\nWhat sound did you actually hear? "
                    "(:Q to quit): "
                ).strip()

                if heard == ":Q":
                    raise KeyboardInterrupt

                if heard:
                    break

                print("Please enter a sound description or 'unclear'.")

            # Original label verification.
            correct = ask_choice(
                "\nIs the original category correct? (Y/N/U): ",
                {"Y", "N", "U"}
            )

            if correct == "QUIT":
                break

            # Audio quality.
            quality_code = ask_choice(
                "\nAudio quality (G=Good/U=Usable/P=Poor): ",
                {"G", "U", "P"}
            )

            if quality_code == "QUIT":
                break

            quality = {
                "G": "Good",
                "U": "Usable",
                "P": "Poor",
            }[quality_code]

            confirmed = ""

            # Automatically derive the final decision.
            if quality == "Poor":

                decision = "EXCLUDE"

            elif correct == "Y":

                decision = "KEEP"
                confirmed = row["actual_category"]

            elif correct == "U":

                decision = "UNCERTAIN"

            else:

                print("\nAvailable 50 categories:")
                print(", ".join(categories))

                while True:

                    confirmed = input(
                        "\nEnter exact corrected category "
                        "(:Q to quit): "
                    ).strip()

                    if confirmed == ":Q":
                        raise KeyboardInterrupt

                    if confirmed not in categories:
                        print("Invalid category. Try again.")
                        continue

                    if confirmed == row["actual_category"]:
                        print(
                            "This is the original category. "
                            "Select Y if correct or U if uncertain."
                        )
                        continue

                    break

                decision = "CORRECT_LABEL"

            notes = input(
                "Notes (optional, :Q to quit): "
            ).strip()

            if notes == ":Q":
                raise KeyboardInterrupt

            # Save complete review.
            df.at[idx, "listened"] = "Yes"
            df.at[idx, "heard_sound"] = heard

            df.at[idx, "label_correct"] = {
                "Y": "Yes",
                "N": "No",
                "U": "Uncertain",
            }[correct]

            df.at[idx, "confirmed_category"] = confirmed
            df.at[idx, "audio_quality"] = quality
            df.at[idx, "review_decision"] = decision
            df.at[idx, "notes"] = notes
            df.at[idx, "review_status"] = "COMPLETED"

            # Save after every recording.
            save(df)

            reviewed += 1

            print("\nREVIEW SAVED:", decision)
            print(
                "Completed:",
                int((df["review_status"] == "COMPLETED").sum())
            )
            print(
                "Remaining:",
                int((df["review_status"] != "COMPLETED").sum())
            )

    except KeyboardInterrupt:
        print("\nReview stopped. Saving progress.")

    finally:
        save(df)

    completed = df[
        df["review_status"] == "COMPLETED"
    ]

    print("\n" + "=" * 65)
    print("HUMAN REVIEW PROGRESS")
    print("=" * 65)

    print("Completed:", len(completed))
    print("Pending:", len(df) - len(completed))

    if not completed.empty:
        print("\nDecision distribution:")
        print(
            completed["review_decision"]
            .value_counts()
            .to_string()
        )

    print("\nSaved:", OUTPUT)
    print("Original review sheet unchanged.")


if __name__ == "__main__":
    main()
