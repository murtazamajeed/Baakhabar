# Vision training

The model was not trained from nothing. It starts from D-FINE Nano, already
trained on COCO by its authors, and was trained further on 2026-12-27 and 28.

- 145 objects: the 80 of COCO, then key, wallet and glasses (rounds 1 to 3), then
  62 more (round 4).
- Picture size 512 instead of 640, because it is faster.
- 2-core CPU, no GPU. About 4 hours for rounds 1 to 3, 5.5 hours for round 4,
  and about 5.5 hours for round 5.
- The first part of the network was kept fixed.

| Round | Passes | What was new |
|---|---|---|
| 1 | 3 | COCO and LVIS photos |
| 2 | 6 | Open Images photos; close-up crops of single objects |
| 3 | 6 | Cut-out keys pasted on other photos |
| 4 | 6 | 62 more objects from Open Images |
| 5 | 7 | More photos of weak objects; close-up crops of them; clearer bird names |

Between rounds only validation photos were looked at. The final model is the last
pass of round 5, which was also the best on the validation photos. In round 5
the mix of photos was changed after pass 1, because objects without new photos
(lion, snake) were being forgotten, and again after pass 3, when the photos without
people were added. Scripts: [training/vision](../../training/vision/README.md).
Results: [results.md](results.md).

One name is used for all kinds of key (house, padlock, cupboard, car), because
they look so alike that separate names would confuse the model.
