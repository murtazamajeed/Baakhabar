# Round 5: weak objects again (2026-12-28)

Kept as used; only paths and headings were changed. Not run again from the start.

Same work folder as [round 4](../round4/README.md), after its last step.
`1` and `4` run in `v2/`, the others in the work folder.

1. `1_pick.py`, download the pictures in `v2/dl5.cfg` to `v2/raw/`, `2_build.py`,
   `3_clean.py`.
2. `train.py`, passes 1 to 3 on `v2/d7.json`, from `r4/ep6.pth`, rate 1.5e-4,
   `FREEZE=stem,stages.0,stages.1,stages.2` and `CL=1`. The number of photos per group
   (`TAKE`) was changed after pass 1; the file shows the last setting.
3. `4_pick_no_people.py`, download `v2/dl6.cfg`, `5_build.py` (uses pass 3).
4. `train.py v2/d8.json r5 r4/ep6.pth 7 1.5e-4 MINUTES`: passes 4 to 7.
5. `app_eval.py v2/d8.json test r5/ep7.pth` and
   `steady_eval.py v2/d8.json MODEL.onnx 150` (set `BAAKHABAR_SRC` to this
   repository's `src/`).
