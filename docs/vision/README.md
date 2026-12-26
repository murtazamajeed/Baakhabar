# Camera object detection documentation

**Status: first version built. Tested with a simulated camera only.** It uses a
ready-made pretrained model. This project has not trained a vision model yet.

The Camera page is part of the same Baakhabar app. The user starts the camera,
and the app draws a box around each object and names it. If it sees something
but is not sure what it is, it says "Unknown object".

| File | Content |
|---|---|
| [architecture.md](architecture.md) | How the camera page works inside |
| [model.md](model.md) | The model, where it comes from, how it was chosen |
| [results.md](results.md) | What was measured, and how |
| [limitations.md](limitations.md) | What it cannot do, and what is not tested |
| [privacy.md](privacy.md) | What happens to camera pictures |
| [licences.md](licences.md) | Model, dataset and package licences |

`data.md` and `training.md` will be added when this project trains a model.

## Objects

The model names the 80 COCO categories, such as person, cat, dog, bottle, cup,
chair, book, laptop, TV and mobile phone.

## Next: training

Decided: the project will train the model on its own list of household objects,
with separate training, validation and test images. Planned source: Open Images.
It has no category for keys, so keys are left for later.

- Test images are never used for training or for choosing settings. Images from
  the same video or session stay in one split.
- Each dataset's licence is checked and recorded before use.

## Not in this version

Choosing between cameras, face recognition, saving pictures, object history,
object alerts and object tracking.
