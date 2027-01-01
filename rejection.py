"""Conservative checks on evidence for the top candidate, independent of question IDs."""
import re
import cv2
import numpy as np

HUES = {"red": 0, "orange": 15, "yellow": 30, "green": 60, "cyan": 90,
        "blue": 120, "purple": 140, "pink": 165}


def subject(text):
    phrase = re.sub(r"^(?:find|show|locate)(?: me)?\s+", "", text.lower().strip())
    phrase = re.sub(r"^someone riding\s+", "", phrase)
    phrase = re.split(r"\s+(?:on|in|inside|outside|within|at|near|beside|between|with|moving|riding|parked|passing|"
                      r"walking|standing|seated|driving|resting|across|behind|by|under|over)\b", phrase)[0]
    words = re.findall(r"[a-z]+", phrase)
    if not words or words[-1] in {"someone", "person", "people", "exchange", "area", "scene"}:
        return None
    if len(words) >= 2 and not words[-1].endswith("us") and words[-1].endswith("s") and words[-2] not in {"a", "an", "the"}:
        return " ".join(words[-2:])
    return words[-1]


def color_fraction(image, color):
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    delta = np.abs(h.astype(int) - HUES[color])
    return float(((np.minimum(delta, 180-delta) <= 8) & (s >= 120) & (v >= 140)).mean())


def bare_object(text):
    """Remove a command prefix only for simple, unmodified object requests."""
    phrase = re.sub(r"^(?:find|show|locate)(?: me)?\s+", "", text.lower().strip()).rstrip(".!?")
    match = re.match(r"^(?:a|an|the) ([a-z]+) (?:on|in|at|near|by|beside|standing|inside|outside|moving|riding|walking|passing)\b", phrase)
    if match and subject(phrase) == match[1]:
        return phrase
    return None


def assess(text, rows, winner, rank, image_path):
    details = {}
    reasons = []
    noun = subject(text)
    if noun:
        values = rank(noun if noun.endswith("s") else "a " + noun).max(axis=1)
        clip = rows[winner][0]
        here = float(max(v for v, row in zip(values, rows) if row[0] == clip))
        best = float(values.max())
        details.update(noun=noun, clip_peak=here, archive_peak=best)
        if best >= .26 and best - here > .022:
            reasons.append("stronger object evidence elsewhere")
        phrase = bare_object(text)
        if phrase and best < .25:
            # Keep the surroundings fixed and replace only the subject.
            neutral = phrase.replace(noun, "thing", 1)
            def fused_at(prompt):
                s = rank(prompt)[winner]
                return float(.35*s[0] + .25*s[1] + .40*s[2:].max()) if len(s) > 2 else float(s[0])
            gain = fused_at(phrase) - fused_at(neutral)
            details["subject_gain"] = gain
            if gain < .005:
                reasons.append("weak subject and little gain over generic context")
    match = re.search(r"\bbright\s+(" + "|".join(HUES) + r")\b", text.lower())
    if match:
        fraction = color_fraction(cv2.imread(str(image_path)), match[1])
        details.update(color=match[1], fraction=fraction)
        if fraction < .001:
            reasons.append("insufficient bright color")
    return dict(details, reasons=reasons)
