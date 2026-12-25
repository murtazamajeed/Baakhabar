"""
Extra sounds taken from CNN14's own AudioSet output (527 labels).

The 50 tested ESC-50 categories still come from our classifier. On top of
them, an AudioSet label that does not duplicate one of the 50 is reported
when CNN14 scores it at least EXTRA_MIN. These scores are independent
per label (they do not add up to 100%) and their accuracy has NOT been
measured in this project.
"""

import re

EXTRA_MIN = 0.5   # not yet tuned on real recordings

# A sound is "unknown" when it is not close to anything the 50-category
# classifier was trained on and CNN14 reports no extra sound either.
# Closeness = mean cosine similarity to the 5 nearest training clips.
# Measured by hiding 10 categories at a time: this value catches about half
# of unseen sounds and wrongly rejects 4-8% of held-out known clips.
UNKNOWN = "unknown_sound"
UNKNOWN_BELOW = 0.83

# An extra sound may only replace the 50-category answer when that answer is
# unsure: not close to the training clips, or a low probability. Without
# this, extras overrode many correct answers (measured on real CNN14 output).
SURE_SIMILARITY = 0.84
SURE_PROBABILITY = 0.9

# "music" is a poor answer when an instrument is also heard, even faintly.
GENERIC_MUSIC = ("music", "musical_instrument")
INSTRUMENT_MIN = 0.2


def _ids(spec):
    out = set()
    for part in spec.split():
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


# AudioSet label indices left out: already covered by the 50 categories,
# or too vague to be a useful answer ("Vehicle", "Noise", "Animal", ...).
SKIP = _ids(
    "16-23 41-47 49 51-53 63 67 72-85 90-91 93-94 96-101 108 111-114 "
    "117-118 122 126-133 200-201 207 283-291 294-295 298-300 306 308-309 "
    "328-333 335-340 343-344 347-353 359-360 374-377 384 386 "
    "395-396 404 406-408 418 421 432-433 437 441-444 448-449 486 491 "
    "500-526")

HIGHLIGHT = {
    "Human voice": ["speech", "male_speech_man_speaking",
                    "female_speech_woman_speaking",
                    "child_speech_kid_speaking", "conversation", "shout",
                    "yell", "screaming", "whispering", "singing"],
    "Vehicles": ["car", "truck", "bus", "motorcycle", "bicycle",
                 "boat_water_vehicle", "traffic_noise_roadway_noise"],
    "Music": [
        "music",
        "musical_instrument",
        "plucked_string_instrument",
        "guitar",
        "electric_guitar",
        "bass_guitar",
        "acoustic_guitar",
        "steel_guitar_slide_guitar",
        "tapping_guitar_technique",
        "strum",
        "banjo",
        "sitar",
        "mandolin",
        "zither",
        "ukulele",
        "keyboard_musical",
        "piano",
        "electric_piano",
        "organ",
        "electronic_organ",
        "hammond_organ",
        "synthesizer",
        "sampler",
        "harpsichord",
        "percussion",
        "drum_kit",
        "drum_machine",
        "drum",
        "snare_drum",
        "rimshot",
        "drum_roll",
        "bass_drum",
        "timpani",
        "tabla",
        "cymbal",
        "hi_hat",
        "wood_block",
        "tambourine",
        "rattle_instrument",
        "maraca",
        "gong",
        "tubular_bells",
        "mallet_percussion",
        "marimba_xylophone",
        "glockenspiel",
        "vibraphone",
        "steelpan",
        "orchestra",
        "brass_instrument",
        "french_horn",
        "trumpet",
        "trombone",
        "bowed_string_instrument",
        "string_section",
        "violin_fiddle",
        "pizzicato",
        "cello",
        "double_bass",
        "wind_instrument_woodwind_instrument",
        "flute",
        "saxophone",
        "clarinet",
        "harp",
        "jingle_bell",
        "bicycle_bell",
        "tuning_fork",
        "chime",
        "wind_chime",
        "harmonica",
        "accordion",
        "bagpipes",
        "didgeridoo",
        "shofar",
        "theremin",
        "singing_bowl"],
    "Alerts & safety": ["doorbell", "telephone", "ringtone",
                        "gunshot_gunfire", "explosion",
                        "smoke_detector_smoke_alarm", "fire_alarm",
                        "car_alarm",
                        "police_car_siren", "ambulance_siren",
                        "fire_engine_fire_truck_siren", "emergency_vehicle",
                        "civil_defense_siren"],
}


# Groups of instruments, used only when no single instrument is heard.
FAMILIES = frozenset("""plucked_string_instrument keyboard_musical percussion
    brass_instrument bowed_string_instrument string_section orchestra
    mallet_percussion rattle_instrument
    wind_instrument_woodwind_instrument""".split())

# Single instruments (no styles of music, no bells or tuning forks).
INSTRUMENTS = frozenset(
    n for n in HIGHLIGHT["Music"]
    if n not in GENERIC_MUSIC and n not in FAMILIES
    and not n.endswith("_music") and not n.startswith("music_")) - {
    "jingle_bell", "bicycle_bell", "tuning_fork", "chime", "wind_chime"}


def slug(label):
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def extra_scores(clipwise, labels):
    """{name: score} for every AudioSet label that is not skipped."""
    return {slug(name): float(clipwise[i])
            for i, name in enumerate(labels) if i not in SKIP}


TAUGHT = "my_"      # names of sounds the user taught; no AudioSet label has it

# The two models give differently scaled numbers. Each set was measured on the
# same recordings (ESC-50 test, FSD50K clips).
PROFILES = {
    "cnn14": dict(EXTRA_MIN=0.5, UNKNOWN_BELOW=0.83, SURE_SIMILARITY=0.84,
                  SURE_PROBABILITY=0.9, INSTRUMENT_MIN=0.2,
                  EXTRA_ALERT_MIN=None),
    "mn40": dict(EXTRA_MIN=0.2, UNKNOWN_BELOW=0.57, SURE_SIMILARITY=0.6,
                 SURE_PROBABILITY=0.5, INSTRUMENT_MIN=0.15,
                  # measured on 1,227 clips; see README
                  EXTRA_ALERT_MIN=0.2),
}


def use_profile(name):
    globals().update(PROFILES[name])


def merge(ranking, extra, similarity=None):
    """Taught sounds first (the user said what they are), then the rest."""
    taught = sorted(((n, p) for n, p in extra.items()
                     if n.startswith(TAUGHT) and p >= EXTRA_MIN),
                    key=lambda kv: -kv[1])
    others = {n: p for n, p in extra.items() if not n.startswith(TAUGHT)}
    out = _merge(ranking, others, similarity)
    if taught:
        out = taught + [kv for kv in out if kv[0] != UNKNOWN]
    # a name can be both a classifier answer and an extra sound (fan)
    seen = set()
    return [kv for kv in out if not (kv[0] in seen or seen.add(kv[0]))]


def _is_music(name):
    """"music" or a style of music, which say nothing about the instrument."""
    return name in GENERIC_MUSIC or name.endswith("_music") \
        or name.startswith("music_")


def _name_the_instrument(heard, extra):
    """If the best extra sound is only "music" (or a family of instruments),
    put a single instrument first. Without one, say plain "music"."""
    if not heard or not (_is_music(heard[0][0]) or heard[0][0] in FAMILIES):
        return heard
    for names in (INSTRUMENTS, FAMILIES):
        played = [(n, p) for n, p in extra.items()
                  if n in names and p >= INSTRUMENT_MIN]
        if played:
            best = max(played, key=lambda kv: kv[1])
            break
    else:
        best = next((kv for kv in heard if kv[0] == "music"), heard[0])
    return [best] + [kv for kv in heard if kv[0] != best[0]]


def _merge(ranking, extra, similarity):
    """Join the extra sounds with the 50-category ranking. The first entry
    is the headline: the best extra sound, unless the 50-category answer is
    sure, which then stays first with the extras right after it. An unknown
    sound gets (UNKNOWN, 0.0) in front: it has no probability."""
    ranking = list(ranking)
    heard = sorted(((n, p) for n, p in extra.items() if p >= EXTRA_MIN),
                   key=lambda kv: -kv[1])
    heard = _name_the_instrument(heard, extra)
    if not heard:
        if similarity is not None and similarity < UNKNOWN_BELOW:
            return [(UNKNOWN, 0.0)] + ranking
        return ranking
    sure = (similarity is not None and ranking
            and similarity >= SURE_SIMILARITY
            and ranking[0][1] >= SURE_PROBABILITY)
    if sure:
        return ranking[:1] + heard + ranking[1:]
    return heard + ranking
