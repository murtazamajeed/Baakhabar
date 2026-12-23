"""Paths and persistent user settings (app_data/settings.json)."""

import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

APP_DATA = ROOT / "app_data"
SETTINGS_PATH = APP_DATA / "settings.json"
HISTORY_DB = APP_DATA / "history.db"
RECORDINGS_DIR = APP_DATA / "recordings"
EXPORTS_DIR = APP_DATA / "exports"
IMG_DIR = ROOT / "assets" / "category_images"
OUTPUTS = ROOT / "outputs"

DEFAULT_SETTINGS = {
    "theme": "dark",                 # "dark" | "light"
    "mic_device": None,              # None = system default
    "live_window": 4.0,              # seconds per prediction
    "live_hop": 1.0,                 # seconds between predictions
    "live_smooth": 2,                # windows averaged
    "confidence_threshold": 0.50,    # below = "low confidence" / "?"
    "wind_filter": False,
    "wind_highpass_hz": 150,
    "ignore_groups": [],             # names from BACKGROUND_GROUPS
    "timeline_window": 5.0,          # seconds per segment in long files
    "alerts_enabled": True,
    "alert_categories": [
        "glass_breaking", "crying_baby", "siren", "fireworks", "dog",
        "car_horn", "police_car_siren", "ambulance_siren",
        "fire_engine_fire_truck_siren", "emergency_vehicle",
        "civil_defense_siren", "car_alarm", "smoke_detector_smoke_alarm",
        "fire_alarm", "gunshot_gunfire", "explosion", "screaming"],
    "alerts_version": 2,
    "alert_min_confidence": 0.60,
    "alert_sound": True,
    "alert_flash": False,            # full-screen visual alert
    "alert_cooldown_s": 10,
    "user_name": "Murtaza Majeed",
    "institution": "",
    "supervisor": "",
}


def _valid(key, value):
    """True if a stored value has the same kind of type as the default."""
    default = DEFAULT_SETTINGS[key]
    if default is None:             # microphone number
        return value is None or type(value) is int
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, (int, float)):
        return type(value) in (int, float)
    if isinstance(default, list):
        return (isinstance(value, list)
                and all(isinstance(x, str) for x in value))
    return isinstance(value, type(default))


class Settings:
    """Thread-safe JSON settings with defaults for missing keys."""

    def __init__(self, path=SETTINGS_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data = dict(DEFAULT_SETTINGS)
        self.load()

    def load(self):
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                for k, v in stored.items():
                    if k in DEFAULT_SETTINGS and _valid(k, v):
                        self._data[k] = v
                # Settings saved before alerts_version 2: add the new alerts.
                if ("alert_categories" in stored
                        and "alerts_version" not in stored):
                    self._data["alert_categories"] = sorted(
                        set(self._data["alert_categories"])
                        | set(DEFAULT_SETTINGS["alert_categories"]))
        except (OSError, ValueError):
            pass

    def save(self):
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
            tmp.replace(self.path)

    def get(self, key):
        with self._lock:
            return self._data.get(key, DEFAULT_SETTINGS.get(key))

    def set(self, key, value, save=True):
        if key not in DEFAULT_SETTINGS:
            raise KeyError(key)
        with self._lock:
            self._data[key] = value
        if save:
            self.save()

    def reset(self):
        with self._lock:
            self._data = dict(DEFAULT_SETTINGS)
        self.save()

    def as_dict(self):
        with self._lock:
            return dict(self._data)


def category_image_path(category):
    for ext in (".jpg", ".png", ".jpeg"):
        p = IMG_DIR / f"{category}{ext}"
        if p.is_file():
            return p
    return None


def pretty(name):
    return str(name).replace("_", " ").title()
