"""Predefined security rules with context memory and actionable recommendations."""
from datetime import datetime

NIGHT_START, NIGHT_END = 22, 6
LOITER_SECONDS = 15   # short because demo clips are ~30 s; adjustable
REPEAT_VISITS = 2
VISIT_GAP_SECONDS = 60  # a longer absence means a new visit
RESTRICTED = ("restricted", "server room", "back fence")
MOVING_ACTIVITIES = ("walk", "run", "jog", "driv", "pass", "cycl")

RECOMMENDATIONS = {
    "restricted_zone": "Trigger perimeter alarm and dispatch on-site security to the restricted sector.",
    "night_person": "Hold drone in hover, engage optical zoom/spotlight, and alert night security.",
    "loitering": "Maintain visual lock on subject, record appearance details, and verify site clearance.",
    "suspicious_activity": "Capture high-resolution burst frames and escalate immediately to response team.",
    "repeat_vehicle": "Cross-check vehicle description against expected deliveries or authorized plates.",
}


def is_night(ts):
    hour = datetime.fromisoformat(ts).hour
    return hour >= NIGHT_START or hour < NIGHT_END


def seconds_between(a, b):
    return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()


def _cap(text):
    text = text.strip()
    return text[0].upper() + text[1:] if text else "Entity"


class RuleEngine:
    """Remembers each entity's visits so it can spot loitering and repeats."""

    def __init__(self):
        self.visits = {}   # entity -> {start, last, count, location}
        self.fired = set()

    def check(self, ts, location, det):
        """Return a list of (rule, severity, message, recommendation) for one detection."""
        entity, type_, label = det["entity"], det["type"], det["label"]
        activity = det.get("activity", "present").lower()
        v = self.visits.get(entity)
        if v is None or v["location"] != location or seconds_between(v["last"], ts) > VISIT_GAP_SECONDS:
            count = v["count"] + 1 if v else 1
            v = self.visits[entity] = {"start": ts, "last": ts, "count": count, "location": location}
        v["last"] = ts

        clock = ts[11:16]
        loc_lower = location.lower()
        pretty = _cap(label)
        found = []

        if type_ == "person":
            if any(word in loc_lower for word in RESTRICTED):
                found.append(("restricted_zone", "high", f"{pretty} in {loc_lower}, {clock}."))
            if is_night(ts):
                found.append(("night_person", "high", f"{pretty} at {loc_lower} at night, {clock}."))
            stayed = seconds_between(v["start"], ts)
            is_moving = any(m in activity for m in MOVING_ACTIVITIES)
            if stayed >= LOITER_SECONDS and not is_moving:
                found.append(("loitering", "medium", f"{pretty} loitering at {loc_lower}, {clock}."))

        if any(word in activity for word in ("fight", "steal", "climb", "break")):
            found.append(("suspicious_activity", "high", f"{pretty}: {det['activity']} at {loc_lower}, {clock}."))

        if type_ == "vehicle" and v["count"] >= REPEAT_VISITS:
            found.append(("repeat_vehicle", "low", f"{pretty} entered {v['count']} times, latest at {loc_lower}, {clock}."))

        # one alert per rule, per entity, per visit
        new = []
        for rule, severity, message in found:
            key = (rule, entity, v["count"])
            if key not in self.fired:
                self.fired.add(key)
                new.append((rule, severity, message, RECOMMENDATIONS.get(rule, "")))
        return new
