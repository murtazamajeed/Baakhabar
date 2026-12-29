# Round 6: weak objects, more of the network trained (2026-12-29)

Kept as used; only paths and headings were changed. Not run again from the start.

Same work folder as [round 5](../round5/README.md), after its last step. `1` runs in
`v2/`, the others in the work folder.

1. `1_pick.py`, download the pictures in `v2/dl7.cfg` to `v2/raw/`, `2_build.py`.
2. `train.py v2/d9.json r6 r5/ep7.pth 5 2e-4 MINUTES` with `FREEZE=stem,stages.0` and
   `CL=1`. Pass 1 used fixed numbers of photos per round instead of per name; the file
   shows the setting of passes 2 to 5.
3. `3_average.py`.
4. `../round5/app_eval.py v2/d9.json test r6/avg70.pth`.
