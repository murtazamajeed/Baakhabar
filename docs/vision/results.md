# Vision results

Everything here was measured by this project on 2026-12-26, with a **simulated
camera on a Linux server**, not on the owner's laptop and not with a real
camera.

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
| Precision, recall, mAP | Not yet measured. |
| How often "Unknown object" is right | Not yet measured. |
| Speed on the owner's laptop | Not yet measured. |
| Anything with a real camera | Not yet measured. |

A quick look at three photos (not an accuracy test): it named a cat, a cup, a
spoon, a table and a person. It also called part of one photo a toothbrush, and
marked an extra box around a spoon as "Unknown object".
