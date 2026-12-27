# Vision data

No pictures are stored in this repository.

| Source | Used for |
|---|---|
| COCO 2017 pictures and boxes | The 80 old objects, so that the model does not forget them |
| LVIS v1 (more labels on COCO pictures) | Key, wallet, glasses |
| Open Images | Close-up photos of keys and wallets. They had no boxes, so this project drew them by hand on 92 photos. Another 99 photos, mostly key rings without a key, teach what is not a key |

| Part | COCO/LVIS photos | Open Images photos | With a key | With a wallet |
|---|---|---|---|---|
| Training | 3,589 | 123 | 164 + 20 | 95 + 39 |
| Validation (choosing settings) | 421 | 15 | 36 + 3 | 21 + 4 |
| Test (used once, at the end) | 1,007 | 53 | 38 + 9 | 21 + 17 |

- Each photo is in one part only. For glasses and the 80 old objects, the test
  photos come from COCO's own validation set, which the original model had not
  been trained on. Some key and wallet test photos are COCO training photos, but
  the original model never had labels for keys or wallets.
- Photos with people where glasses were not checked by LVIS were left out.
- Boxes of old objects in the Open Images photos were made by the original model.
- For the last round, 26 key pictures (single keys and small bunches) were cut
  out of training photos and pasted on other training photos.

Pinterest, YouTube and Objects365 were not used because of their terms.
