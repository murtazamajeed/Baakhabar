"""Make the camera's ONNX model from the official D-FINE Nano checkpoint.

Only needed to rebuild the file; the app downloads it ready-made. Needs a
D-FINE source folder and its requirements, plus the `onnx` package:

    git clone https://github.com/Peterande/D-FINE
    (checkpoint: see CHECKPOINT_URL)
    python src/export_vision_model.py D-FINE dfine_n_coco.pth dfine_n_coco.onnx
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
    if hashlib.sha256(data).hexdigest() != CHECKPOINT_SHA256:
        sys.exit("This is not the expected checkpoint (checksum differs).")
    sys.path.insert(0, str(Path(source).resolve()))
    import onnx
    import torch
    from src.core import YAMLConfig
    from src.data.dataset.coco_dataset import mscoco_category2name

    cfg = YAMLConfig(str(Path(source) / "configs/dfine/"
                         "dfine_hgnetv2_n_coco.yml"), resume=checkpoint)
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg.model.load_state_dict(state["ema"]["module"] if "ema" in state
                              else state["model"])

    class Deployed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.post = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            return self.post(self.model(images), orig_target_sizes)

    torch.onnx.export(
        Deployed().eval(),
        (torch.rand(1, 3, 640, 640), torch.tensor([[640, 640]])), output,
        input_names=["images", "orig_target_sizes"],
        output_names=["labels", "boxes", "scores"], opset_version=17,
        do_constant_folding=True, dynamo=False)
    model = onnx.load(output)
    # Output number i is the i-th COCO category, not COCO's own category ID.
    onnx.helper.set_model_props(model, {
        "names": json.dumps(list(mscoco_category2name.values())),
        "source": f"D-FINE {SOURCE_COMMIT}, {CHECKPOINT_URL}",
        "license": "Apache-2.0, Copyright (c) 2024 The D-FINE Authors",
        "changes": "Converted from PyTorch to ONNX; weights unchanged"})
    onnx.checker.check_model(model)
    onnx.save(model, output)
    print(output, hashlib.sha256(Path(output).read_bytes()).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
