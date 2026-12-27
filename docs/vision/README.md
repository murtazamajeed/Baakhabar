# Camera object detection documentation

**Status: working, with a model trained further by this project.** The trained
model has been tested on stored photos and a simulated camera, not yet on the
owner's laptop.

The Camera page is part of the same Baakhabar app. The user starts the camera,
and the app draws a box around each object and names it. If it sees something
but is not sure what it is, it says "Unknown object".

| File | Content |
|---|---|
| [architecture.md](architecture.md) | How the camera page works inside |
| [model.md](model.md) | The model, where it comes from, how it was chosen |
| [data.md](data.md) | Which photos were used, and how they were split |
| [training.md](training.md) | How the model was trained |
| [results.md](results.md) | What was measured, and how |
| [limitations.md](limitations.md) | What it cannot do, and what is not tested |
| [privacy.md](privacy.md) | What happens to camera pictures |
| [licences.md](licences.md) | Model, dataset and package licences |

## Objects

83: the 80 COCO categories (such as person, cat, dog, bottle, cup, chair, book,
laptop, TV, mobile phone, scissors and remote) plus key, wallet and glasses.

## Next

- Try the trained model on the laptop.
- More kinds of object (birds, trees, home items), which needs a longer training.
  Test photos are never used for training or for choosing settings.

## Not in this version

Choosing between cameras, face recognition, saving pictures, object history,
object alerts and object tracking.
