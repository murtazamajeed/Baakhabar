"""
SoundSense AI - professional desktop application (PySide6).

    pip install PySide6 pyqtgraph
    python src/soundsense_gui.py

The older Tkinter GUI (src/app.py) is kept as a fallback.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from soundsense_app.ui.main_window import run  # noqa: E402

if __name__ == "__main__":
    sys.exit(run())
