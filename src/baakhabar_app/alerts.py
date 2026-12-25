"""Alert rules for the Live Monitor."""

import time

import baakhabar_extra as extra


class AlertManager:
    def __init__(self, settings):
        self.settings = settings
        self._last = {}
        self._active = set()

    def _min_confidence(self, category, base):
        """Confidence an alert needs. Extra sounds (not one of the 50 the
        classifier answers, not taught) can have their own lower limit."""
        own = getattr(extra, "EXTRA_ALERT_MIN", None)
        if (own is not None and base and category not in base
                and not category.startswith(extra.TAUGHT)
                and category != extra.UNKNOWN):
            return own
        return float(self.settings.get("alert_min_confidence"))

    def new_alerts(self, ranking, threshold, now=None, base=()):
        """Alerts for sounds that have just started. Pass the UNFILTERED
        ranking, so hiding background sounds never hides an alert."""
        heard = {c: p for c, p in ranking
                 if p >= min(threshold, self._min_confidence(c, base))}
        fired = [(c, p) for c, p in heard.items()
                 if c not in self._active and self.check(c, p, now, base)]
        # A sound still below the alert confidence is not "active" yet.
        wanted = self.settings.get("alert_categories") or []
        self._active = {c for c, p in heard.items()
                        if c not in wanted
                        or p >= self._min_confidence(c, base)}
        return fired

    def quiet(self):
        self._active.clear()

    def check(self, category, confidence, now=None, base=()):
        """True if this detection should raise an alert now."""
        s = self.settings
        if not s.get("alerts_enabled"):
            return False
        if category not in (s.get("alert_categories") or []):
            return False
        if confidence < self._min_confidence(category, base):
            return False
        now = time.time() if now is None else now
        if now - self._last.get(category, -1e9) < float(
                s.get("alert_cooldown_s")):
            return False
        self._last[category] = now
        return True

    def reset(self):
        self._last.clear()
        self._active.clear()
