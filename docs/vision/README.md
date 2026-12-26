# Camera object detection documentation

**Status: planned. Nothing is built, trained or measured yet.**

## Goal

A Camera page in the same Baakhabar app. The user starts the camera, and the
app draws a box around each object and names it. If it sees something but is
not sure what it is, it says "Unknown object".

## Decided

- One application and one window. The camera has its own code and
  documentation, separate from the sound system.
- Everything runs on the user's computer. Images are not saved or uploaded.
- The model will be trained by this project, with separate training,
  validation and test images. Ready-made pretrained models may be used.

## Still to be decided in the implementation plan

- Which pretrained model to start from, and its licence.
- Which objects to train, and from which datasets. Each dataset's licence is
  checked and recorded before use.
- Where training runs.
- How "Unknown object" is decided and tested. It will not catch every
  unfamiliar object.

## Rules for results

- Test images are never used for training or for choosing settings. Images from
  the same video or session stay in one split.
- A figure is written here only after this project has measured it, with the
  model, hardware, test data, and whether a real camera was used. Published
  figures from others are labelled as such.

| Measurement | Result |
|---|---|
| Detection quality (precision, recall, mAP) | Not yet measured. |
| Speed (inference time, frames per second) | Not yet measured. |
| CPU and memory use, alone and with sound running | Not yet measured. |

## Not in the first version

Face recognition, saving camera images, object history, object alerts and
object tracking.

Separate files (architecture, model, data, training, results, limitations,
privacy, licences) will be added here with the implementation.
