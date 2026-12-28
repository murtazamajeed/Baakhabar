"""Keeps names and boxes steady from one picture to the next.

The model looks at every picture on its own, so a name can jump for a single
picture. Here the last pictures vote. Only names and boxes are remembered, for
a moment and in memory; never the picture.
"""

import time

from .detector import MAX_OBJECTS, UNKNOWN, Detection, _iou

KEEP = 0.7            # how much an older picture's vote still counts
SWITCH = 2.0          # a new name must be this much stronger than the old one
UNKNOWN_AFTER = 3     # pictures before an unknown object is shown
HOLD_SECONDS = 0.35   # an object that is missed this briefly stays


class _Track:
    def __init__(self, d, now):
        self.votes = {}
        self.scores = {}
        self.name = d.name
        self.seen = 0
        self.add(d, now)

    def add(self, d, now):
        same_place = self.seen and _iou(self.box, d.box) > 0.8
        self.box = (tuple((a + 2 * b) / 3 for a, b in zip(self.box, d.box))
                    if same_place else d.box)
        self.seen += 1
        self.last = now
        self.votes = {n: v * KEEP for n, v in self.votes.items()
                      if v * KEEP > 0.02}
        self.votes[d.name] = self.votes.get(d.name, 0.0) + d.score
        self.scores[d.name] = d.score
        best = max(self.votes, key=self.votes.get)
        # A name is worth more than "unknown", so it replaces it at once.
        if self.name == UNKNOWN and d.name != UNKNOWN:
            self.name = d.name
        elif self.votes[best] > SWITCH * self.votes.get(self.name, 0.0):
            self.name = best

    def shown(self):
        return self.name != UNKNOWN or self.seen >= UNKNOWN_AFTER

    def detection(self):
        return Detection(self.name, self.scores[self.name], self.box)


def _near(a, b):
    """Is this the same object that moved? Compares centres and sizes."""
    aw, ah, bw, bh = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    return (abs(a[0] + a[2] - b[0] - b[2]) < aw + bw
            and abs(a[1] + a[3] - b[1] - b[3]) < ah + bh
            and 0.5 < (aw * ah) / (bw * bh) < 2)


class Steady:
    def __init__(self):
        self.tracks = []

    def update(self, detections, now=None):
        now = time.monotonic() if now is None else now
        pairs = []
        for i, t in enumerate(self.tracks):
            for j, d in enumerate(detections):
                iou = _iou(t.box, d.box)
                if iou > 0.4:
                    pairs.append((1 + iou, i, j))
                elif d.name == t.name != UNKNOWN and _near(t.box, d.box):
                    pairs.append((iou, i, j))
        used_t, used_d = set(), set()
        for _, i, j in sorted(pairs, reverse=True):
            if i not in used_t and j not in used_d:
                self.tracks[i].add(detections[j], now)
                used_t.add(i)
                used_d.add(j)
        fresh = [t for i, t in enumerate(self.tracks) if i in used_t]
        fresh += [_Track(d, now) for j, d in enumerate(detections)
                  if j not in used_d]
        # A missed object stays for a moment, unless something else is there.
        held = [t for i, t in enumerate(self.tracks) if i not in used_t
                and now - t.last <= HOLD_SECONDS
                and not any(_iou(t.box, f.box) > 0.3 for f in fresh)]
        self.tracks = fresh + held
        out = [t.detection() for t in self.tracks if t.shown()]
        return sorted(out, key=lambda d: -d.score)[:MAX_OBJECTS]
