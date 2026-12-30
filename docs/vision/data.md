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

## Round 4: 62 more objects

11,934 more Open Images photos: 9,432 for training, 710 for validation and 1,792
for the test, each from Open Images' own part of that name. For each new object
there are up to 130 training and 25 test photos in which it is large.

- Not everything in a photo has a label. Where a common thing (a tree, a door) was
  not checked by people, an answer with that name counted only a little as wrong
  during training.
- The round 3 model added labels for old objects. 2,972 doubtful ones were removed.
- About 1,400 photos from the earlier rounds were mixed into each pass, so that old
  objects are not forgotten.

## Round 5: weak objects again

9,979 more photos from Open Images' training part; the validation and test photos
stayed the same.

- 7,351 photos, mostly of the names that were weak in round 4.
- 2,628 photos without people, because most earlier photos of guitars, pianos and
  headphones showed a person using them.
- In 2,202 places people had given one bird two or three of the names duck, goose
  and swan. These were taught as "bird". 403 other second names were removed.
- The round 4 model, and for the second part the model after pass 3, added labels
  for other objects. Doubtful ones were not used.

## Round 6

4,300 more photos from Open Images' training part, without people, of the names that
were still weak. Photos with vehicles were left out for door and window, and labels
of car windows and vehicle doors were removed from earlier photos. The round 5 model
added labels for other objects. Validation and test photos stayed the same.

Pinterest, YouTube and Objects365 were not used because of their terms.
