# Vision results

Everything here was measured by this project on a Linux server with stored photos
or a **simulated camera**, not on the owner's laptop and not with a real camera.

## Current model: 62 more objects, 2026-12-28

Test photos from Open Images' own test part, one main object each, not used for
training or choosing settings. "Right" means the app would show that name on the
object.

**New objects together: 837 of 1537 right (54%).** The other answers were a wrong
name (435), "Unknown object" (156), nothing (89), or only "bird" (20).

| Right | Objects (right / photos) |
|---|---|
| 70% or more | helicopter 25/25, flower 24/25, bin 21/25, coin 21/25, eagle 21/25, duck 20/25, washing machine 20/25, candle 19/25, flag 19/25, lion 19/25, penguin 19/25, picture frame 19/25, ladder 18/25, owl 18/25, printer 18/25 |
| 50% to 70% | box 17/25, camera 17/25, hat 17/25, mirror 17/25, tiger 17/25, fan 16/25, frying pan 16/25, goat 16/25, kettle 16/25, shoe 16/25, snake 16/25, monkey 15/25, pen 15/25, pillow 15/25, rabbit 15/25, sparrow 15/25, butterfly 13/25, jug 13/25, squirrel 13/25 |
| 30% to 50% | camel 12/25, chicken 12/25, curtain 12/25, piano 12/25, spider 12/25, tablet 12/25, bee 11/25, house 11/25, light bulb 11/25, plate 11/25, watch 11/25, tap 5/12, shelf 10/25, cupboard 9/25, headphones 9/25, lizard 9/25, parrot 9/25, tree 9/25, fish 8/25 |
| Less than 30% | door 7/25, drum 7/25, lamp 7/25, street light 7/25, guitar 4/25, stairs 4/25, swan 4/25, window 4/25, goose 2/25 |

Swans and geese are mostly called "duck"; tablets are often called "cell phone".

**Objects it already knew**, compared with the model before (round 3)

| Test photos | Round 3 | Now |
|---|---|---|
| 14 everyday objects, Open Images (255 photos) | 169 right | 181 right |
| Key close-ups (9) | 6 | 5 |
| Wallet close-ups (17) | 12 | 11 |
| Mobile phone, cut from photos (42) | 31 | 27 |
| Cup, cut from photos (60) | 45 | 42 |
| Bottle, cut from photos (60) | 45 | 40 |
| Whole crowded photos (1,007), mAP 50-95 of the 80 old objects | 0.441 | 0.417 |
| "Key" or "wallet" shown on 27 key rings without a key | 6 times | never |

So it knows many more objects and is slightly weaker on some old ones. Key and
wallet photos here went through the training code's picture resizing; through the
app's own code round 3 got 13 of 17 wallets.

**Speed**, simulated camera, 2 CPU cores at 2.80 GHz: 103 ms per detection and 9.7
detections per second with sound running; a sound answer still came every second;
CPU 61%.

## Round 3 model compared with the original, 2026-12-27

Test photos that were not used in training or for choosing anything
([data.md](data.md)). "Right" means the app would show the right name on the
object (its own limits: name from a score of 0.50).

**Close-up photos of keys and wallets** (Open Images, through the app's own code)

| | Photos | Original: right | Trained: right |
|---|---|---|---|
| Key | 9 | 0 | 6 |
| Wallet | 17 | 0 | 13 |

**One object cut out large from an ordinary photo** (COCO and LVIS)

| | Pictures | Original: right | Trained: right |
|---|---|---|---|
| Key | 5 | 0 | 2 |
| Wallet | 19 | 0 | 15 |
| Glasses | 35 | 0 | 21 |
| Mobile phone | 42 | 28 | 31 |
| Scissors | 9 | 4 | 5 |
| Remote | 25 | 12 | 17 |
| Book | 60 | 27 | 34 |
| Cup | 60 | 40 | 45 |
| Bottle | 60 | 38 | 45 |

The original model has no names for key, wallet and glasses, so it could not be
right there. These are small numbers of photos.

**What got worse**

- Whole photos with many, often small objects (1,007 photos, 80 old objects):
  average precision (mAP 50-95) went from 0.491 to 0.441. Before training, the
  original scored 0.456 at the new smaller picture size, so most of the loss is
  from the size.
- Very small keys in ordinary photos are almost never found (0.01).
- A phone was called a wallet in 5 of 42 pictures. This could not happen before.
- 27 photos of key rings and similar things without a key: "key" shown in 3 and
  "wallet" in 3. The original showed "scissors" in 6.

**Speed** (sound and camera together, 2 CPU cores at 2.10 GHz, simulated camera)

| | Original, 640 | Trained, 512 |
|---|---|---|
| Time per detection | 101 ms | 87 ms |
| Detections per second (limit 10) | 9.8 | 9.8 |
| Time per sound answer | 119 ms | 134 ms |
| CPU (all cores) | 57% | 52% |

One run each; a sound answer still came every second.

## Original model, 2026-12-26

- Model: D-FINE Nano ONNX ([model.md](model.md)), ONNX Runtime 1.29.0, 1 thread
- Computer: Intel Xeon 2.80 GHz, 2 CPU cores, no GPU, Python 3.13
- Input: one still photo sent as 640 x 480 camera frames, about 30 per second
- Sound: the real MN40 model on simulated microphone noise
- Each row: one run of 12 seconds of the whole app, window not on a real screen

| Running | Detections per second | Time per detection | Time per sound answer | CPU (all cores) | App memory |
|---|---|---|---|---|---|
| Sound only | - | - | 99 ms | 9% | 1,376 MB |
| Sound and camera | 5.0 | 137 ms | 139 ms | 45% | 1,476 MB |
| Camera only | 5.0 | 148 ms | - | 42% | 1,476 MB |

- The limit in the code was 5 detections per second when this was measured.
- With both running, a sound answer still came every second (longest gap 1.01 s).
- The window's longest delay was 10 ms with both running.
- Opening the model took 0.3 s.
- Memory includes the sound model, which stays loaded.

## Faster detection, 2026-12-27

The limit was raised from 5 to 10 detections per second. Same model, input and
method as above, on a server with 2 CPU cores at 2.10 GHz, so compare only
within this table.

| Sound and camera together | Limit 5 | Limit 10 |
|---|---|---|
| Detections per second | 5.0 | 9.8 |
| Time per detection | 104 ms | 101 ms |
| Time per sound answer | 104 ms | 119 ms |
| Longest gap between sound answers | 1.04 s | 1.01 s |
| CPU (all cores) | 34% | 57% |

A slower computer will not reach 10 per second.

## Not measured

| Not measured | |
|---|---|
| How often "Unknown object" is right | Not yet measured. |
| Speed on the owner's laptop | Not yet measured. |
| Anything with a real camera | Not yet measured. |

A quick look at three photos (not an accuracy test): it named a cat, a cup, a
spoon, a table and a person. It also called part of one photo a toothbrush, and
marked an extra box around a spoon as "Unknown object".
