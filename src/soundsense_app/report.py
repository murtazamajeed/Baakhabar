"""Daily sound report built from the history."""

from collections import Counter


def daily_report(rows, day):
    """rows: History.list() results. day: 'YYYY-MM-DD'.
    Returns (table, busiest_hour). The table holds one dict per sound."""
    sounds, hours = {}, Counter()
    for r in sorted(rows, key=lambda r: r["ts"]):
        if not r["ts"].startswith(day) or r["category"] in (None,
                                                            "background"):
            continue
        t = r["ts"][11:]
        s = sounds.setdefault(r["category"], {
            "sound": r["category"], "times": 0, "first": t, "last": t,
            "alerts": 0})
        s["times"] += 1
        s["last"] = t
        s["alerts"] += r["note"] == "alert"
        hours[t[:2]] += 1
    table = sorted(sounds.values(), key=lambda s: (-s["times"], s["sound"]))
    busiest = f"{hours.most_common(1)[0][0]}:00" if hours else None
    return table, busiest
