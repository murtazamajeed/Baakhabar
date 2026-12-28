"""Make the camera's ONNX model from a D-FINE Nano checkpoint: the one trained
by this project (it carries its own names and picture size), or the official one.

Only needed to rebuild the file; the app downloads it ready-made. Needs a
D-FINE source folder and its requirements, plus the `onnx` package:

    git clone https://github.com/Peterande/D-FINE
    (official checkpoint: see CHECKPOINT_URL)
    python src/export_vision_model.py D-FINE baakhabar_objects_2.pth out.onnx
"""

import hashlib
import json
import sys
from pathlib import Path

SOURCE_COMMIT = "c09540b2475cc6eff45b1e1322bbb28eea19bb26"
CHECKPOINT_URL = ("https://github.com/Peterande/storage/releases/download/"
                  "dfinev1.0/dfine_n_coco.pth")
CHECKPOINT_SHA256 = ("41973938d2784d38a9836990d805b839"
                     "2855ebf611aba55f0f7add90e110744c")


def main(source, checkpoint, output):
    data = Path(checkpoint).read_bytes()
    official = hashlib.sha256(data).hexdigest() == CHECKPOINT_SHA256
    sys.path.insert(0, str(Path(source).resolve()))
    import onnx
    import torch
    from src.core import YAMLConfig
    from src.data.dataset.coco_dataset import mscoco_category2name

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if official:
        names, size = list(mscoco_category2name.values()), 640
        changes = "Converted from PyTorch to ONNX; weights unchanged"
    elif "names" in state and "size" in state:
        names, size = state["names"], state["size"]
        changes = ("Trained further by the Baakhabar project on COCO, LVIS and "
                   "Open Images pictures; converted to ONNX")
    else:
        sys.exit("This is not a checkpoint this script knows.")
    cfg = YAMLConfig(str(Path(source) / "configs/dfine/"
                         "dfine_hgnetv2_n_coco.yml"), resume=checkpoint,
                     eval_spatial_size=[size, size], num_classes=len(names),
                     remap_mscoco_category=False)
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    weights = state["ema"]["module"] if "ema" in state else state["model"]
    # The anchors depend on the picture size and are made by the model itself.
    missing = cfg.model.load_state_dict(
        {k: v for k, v in weights.items()
         if "anchors" not in k and "valid_mask" not in k}, strict=False)
    if any("anchors" not in k and "valid_mask" not in k
           for k in missing.missing_keys):
        sys.exit("The checkpoint does not fit the model.")

    class Deployed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.post = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            return self.post(self.model(images), orig_target_sizes)

    torch.onnx.export(
        Deployed().eval(),
        (torch.rand(1, 3, size, size), torch.tensor([[size, size]])), output,
        input_names=["images", "orig_target_sizes"],
        output_names=["labels", "boxes", "scores"], opset_version=17,
        do_constant_folding=True, dynamo=False)
    model = onnx.load(output)
    # Output number i is names[i], not COCO's own category ID.
    onnx.helper.set_model_props(model, {
        "names": json.dumps(names),
        "source": f"D-FINE {SOURCE_COMMIT}, {CHECKPOINT_URL}",
        "license": "Apache-2.0, Copyright (c) 2024 The D-FINE Authors",
        "changes": changes})
    onnx.checker.check_model(model)
    onnx.save(model, output)
    print(output, hashlib.sha256(Path(output).read_bytes()).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
