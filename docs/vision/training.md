# Vision training

The model was not trained from nothing. It starts from D-FINE Nano, already
trained on COCO by its authors, and was trained further on 2026-12-27.

- 83 objects: the 80 of COCO plus key, wallet and glasses.
- Picture size 512 instead of 640, because it is faster.
- 2-core CPU, no GPU. About 4 hours in total.
- The first part of the network was kept fixed.

| Round | Passes | What was new |
|---|---|---|
| 1 | 3 | COCO and LVIS photos |
| 2 | 6 | Open Images photos; close-up crops of single objects |
| 3 | 6 | Cut-out keys pasted on other photos |

Between rounds only validation photos were looked at. The final model is the last
pass of round 3. Scripts: [training/vision](../../training/vision/README.md).
Results: [results.md](results.md).

One name is used for all kinds of key (house, padlock, cupboard, car), because
they look so alike that separate names would confuse the model.
