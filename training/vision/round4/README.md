# Round 4: 62 more objects (2026-12-27 and 28)

Kept as used; only paths and headings were changed. Not run again from the start.

Work folder as in [the first rounds](../README.md), with a sub-folder `v2/` for the
new lists and pictures.

1. In `v2/`: `cls.csv` is Open Images' `oidv7-class-descriptions-boxable.csv`;
   `hl_train.csv`, `hl_validation.csv` and `hl_test.csv` are its
   `*-annotations-human-imagelabels-boxable.csv` files.
2. `1_pick.py`, download the chosen pictures to `v2/raw/`, `2_boxes.py`.
3. In the work folder: `3_build.py`, `4_clean.py`.
4. `train.py v2/d6.json r4 r3/ep6.pth 6 RATE MINUTES`, with
   `FREEZE=stem,stages.0,stages.1,stages.2` and `CL=1`. The rate was 2e-4 for
   passes 1-2 (then planned as 5 passes) and 3e-4 for passes 3-6. It continues from the last finished pass.
5. `app_eval.py v2/d6.json test r4/ep6.pth` (set `BAAKHABAR_SRC` to this
   repository's `src/`).
