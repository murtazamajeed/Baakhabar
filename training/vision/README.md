# Scripts that trained the camera model

Kept as they were used on 2026-12-26 and 27; only paths and headings were changed
since. The whole chain has not been run again from the start. What was done and
why: [training.md](../../docs/vision/training.md).

Run them in number order in one work folder. Set `DFINE_DIR` to a folder that
holds the D-FINE source as `src/` and `dfine_n_coco.pth`.

- `open_images_boxes.json`: the boxes this project drew by hand on Open Images
  pictures (class 80 key, 81 wallet; an empty list is a picture with neither).
- `train.py` is the version used for round 3. Rounds 1 and 2 used earlier
  versions without pasted keys (both) and without close-up crops (round 1).
- For round 3, `4_cut_keys.py` writes to `cut/`. These cut-outs were good and were
  copied to `keys/`: 0-8, 10-15, 17, 19, 21, 23, 24, 29, 30, 33, 34, 36, 38.
