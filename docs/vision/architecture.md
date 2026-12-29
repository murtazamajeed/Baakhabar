# Camera architecture

| Part | File | Job |
|---|---|---|
| Camera | `src/baakhabar_app/vision/camera.py` | Opens the computer's default camera with Qt Multimedia, reports errors, releases it |
| Detector | `src/baakhabar_app/vision/detector.py` | Opens the model with ONNX Runtime and finds objects in one picture |
| Steady names | `src/baakhabar_app/vision/steady.py` | Lets the last few pictures vote on each name |
| Worker | `src/baakhabar_app/vision/worker.py` | Runs the detector in its own thread |
| Model file | `src/baakhabar_app/vision/model_file.py` | Path, checksum and one-time download |
| Page | `src/baakhabar_app/ui/page_camera.py` | Picture, boxes, status, Start and Stop |

## From camera to name

1. The camera format closest to 640 x 480 is chosen. At most 15 pictures per
   second are shown.
2. The worker keeps only the newest picture and detects at most 10 times per
   second. Older pictures are dropped, so no queue builds up.
3. The picture is stretched to the model's own size (512 x 512) and scaled to 0-1, as in the model's
   own preparation.
4. The model gives labels, boxes and scores. Boxes are fractions of the
   picture, so they fit at any window size.
5. Score 0.50 or more: the name is shown. From 0.35 to 0.50: "Unknown object".
   Below that: nothing. Repeated boxes for one object are removed.
6. If the model answers both "bird" and a kind of bird for one bird, the kind is shown.
7. The last few pictures vote on each name, so that it does not jump. A name is
   shown at once; "Unknown object" only after 3 pictures. An object that is missed
   stays for up to 0.35 seconds. Only names and boxes are remembered, in memory,
   until the camera stops.

The limits in step 5 were chosen by hand. How strongly pictures vote was chosen on
validation photos.

## Start, stop and errors

- The model loads only when the camera is first started, and is then reused.
- Stop, leaving the page, or closing the app releases the camera. Minimising
  the window does not stop it.
- No camera, a disconnected camera, a camera error, or no picture for 6 seconds
  stops the camera and shows a message.

## Separation from sound

Sound modules never import vision modules (there is a test for this). The model
runs in ONNX Runtime with at most half of the CPU cores and at most 4 threads,
so PyTorch's settings for the sound model are not touched. The camera uses no
sound settings and writes nothing to History.

## Tests

`python -m unittest discover tests` needs no camera, internet or model file.
