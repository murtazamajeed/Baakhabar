# Baakhabar

A desktop app that tells you which everyday sound it hears, from the microphone
or an audio file, and alerts you to important ones. It is made with people who
are deaf or hard of hearing in mind.

- **Sound recognition:** working. [Documentation](docs/sound/README.md)
- **Camera object detection:** first version, not yet tried with a real camera.
  [Documentation](docs/vision/README.md)

It is a research prototype and can miss sounds. Do not rely on it in place of a
smoke or fire alarm.

## Requirements

Python, and the packages in `requirements.txt` (it includes the line for the
CPU version of PyTorch). It runs on the CPU. The commands are for Windows
PowerShell.

## Install and run

```powershell
pip install -r requirements.txt
python src/download_mn40.py          # label file + 274 MB weights, once
python src/baakhabar_gui.py
```

The first time you start the camera, the app asks before it downloads its object
detection model (15 MB).

If you use a virtual environment, first run `.\.venv\Scripts\Activate.ps1`.

## Without the MN40 weights: CNN14

The app then uses the CNN14 model.
`$env:BAAKHABAR_MODEL="cnn14"` forces CNN14. Its classifier is not stored in git.
Do the PANNs setup, then train it once (about a minute, no raw audio needed):

```powershell
python src/train_final_panns.py
```

### PANNs setup

`panns_inference` downloads with `wget`, which Windows
lacks, so fetch the two files manually:

```powershell
New-Item -ItemType Directory -Force "$HOME\panns_data" | Out-Null
curl.exe -L -o "$HOME\panns_data\class_labels_indices.csv" http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv
curl.exe -L -o "$HOME\panns_data\Cnn14_mAP=0.431.pth" "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
```

## More

- [Command-line tools and the older app](docs/sound/README.md#commands)
- [Results](docs/sound/results.md) and [limitations](docs/sound/limitations.md)
- [Licences](docs/sound/licences.md): ESC-50 is for non-commercial use, and
  Baakhabar itself has no licence yet.
- Camera: [results](docs/vision/results.md), [limitations](docs/vision/limitations.md),
  [privacy](docs/vision/privacy.md), [licences](docs/vision/licences.md)
- [Project status](PROJECT_CONTEXT.md)
