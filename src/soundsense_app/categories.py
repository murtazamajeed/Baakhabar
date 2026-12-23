"""ESC-50 major category groups (Categories and Model Stats pages)."""

from . import config  # noqa: F401  (puts src/ on sys.path)
from soundsense_extra import HIGHLIGHT  # noqa: E402

CATEGORY_GROUPS = {
    "Animals": ["dog", "rooster", "pig", "cow", "frog", "cat", "hen",
                "insects", "sheep", "crow"],
    "Nature & water": ["rain", "sea_waves", "crackling_fire", "crickets",
                       "chirping_birds", "water_drops", "wind",
                       "pouring_water", "toilet_flush", "thunderstorm"],
    "Human sounds": ["crying_baby", "sneezing", "clapping", "breathing",
                     "coughing", "footsteps", "laughing", "brushing_teeth",
                     "snoring", "drinking_sipping"],
    "Home & office": ["door_wood_knock", "mouse_click", "keyboard_typing",
                      "door_wood_creaks", "can_opening", "washing_machine",
                      "vacuum_cleaner", "clock_alarm", "clock_tick",
                      "glass_breaking"],
    "Urban & outdoor": ["helicopter", "chainsaw", "siren", "car_horn",
                        "engine", "train", "church_bells", "airplane",
                        "fireworks", "hand_saw"],
}


# Extra sounds recognised by CNN14 itself (see soundsense_extra.py).
CATEGORY_GROUPS.update(HIGHLIGHT)
EXTRA_NAMES = [c for names in HIGHLIGHT.values() for c in names]


def group_of(category):
    for g, cats in CATEGORY_GROUPS.items():
        if category in cats:
            return g
    return "Other"
