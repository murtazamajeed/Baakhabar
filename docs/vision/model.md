# Vision model

**D-FINE Nano, trained on COCO by its authors.** Baakhabar uses it unchanged.

| | |
|---|---|
| Project | <https://github.com/Peterande/D-FINE> |
| Source version | commit `c09540b2475cc6eff45b1e1322bbb28eea19bb26` |
| Original checkpoint | `dfine_n_coco.pth`, <https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_n_coco.pth> |
| Checkpoint SHA-256 | `41973938d2784d38a9836990d805b8392855ebf611aba55f0f7add90e110744c` |
| File the app uses | `dfine_n_coco.onnx`, 15 MB, from this repository's release `vision-model-1` |
| ONNX SHA-256 | `0a2da44dc17a6db152eb29905640fd649376b2f1810b0a2451732bd8f535d2b6` |
| Stored at | `app_data/models/` (not in git) |

The authors publish a PyTorch file. `src/export_vision_model.py` converted it to
ONNX with PyTorch 2.15.0; the weights are unchanged. On one random input, the
scores of both versions differed by at most 0.0000013. The object names are
stored inside the ONNX file in the model's own output order.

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
