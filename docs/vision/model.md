# Vision model

**D-FINE Nano, trained further by this project** on everyday photos to add keys,
wallets, glasses and 62 more ([training.md](training.md)). It names 145 objects.

| | |
|---|---|
| File the app uses | `baakhabar_objects_3.onnx`, 15 MB, from this repository's release `vision-model-4` |
| SHA-256 | `6492bfbe43f423a5d79d92cb8a120decfbb63e9b8071f8f9fa0fd1f3fd1d1c7a` |
| Picture size | 512 x 512 |
| Stored at | `app_data/models/` (not in git) |
| Started from | `dfine_n_coco.pth`, <https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_n_coco.pth> |
| Its SHA-256 | `41973938d2784d38a9836990d805b8392855ebf611aba55f0f7add90e110744c` |
| D-FINE source | <https://github.com/Peterande/D-FINE>, commit `c09540b2475cc6eff45b1e1322bbb28eea19bb26` |

`src/export_vision_model.py` converts the trained PyTorch file to ONNX. The object
names are stored inside the ONNX file, and the app reads the names and the picture
size from it. The first version of the Camera page used the original model
without further training.

## Why this model

Published figures from the models' authors, **not measured by Baakhabar**:

| | D-FINE Nano | SSDLite320 MobileNetV3 (TorchVision) |
|---|---|---|
| COCO box mAP | 42.8 | 21.3 |
| Parameters | 4 M | 3.4 M |
| GFLOPs | 7 | 0.58 |

D-FINE Nano was chosen for its better detection and stated licence. It needs
more computing. If it is too slow on the owner's laptop, SSDLite is the
fallback. Ultralytics YOLO was not used because of its AGPL-3.0 licence.

ONNX Runtime is used because it is small and its CPU threads can be limited
separately from the sound model.
