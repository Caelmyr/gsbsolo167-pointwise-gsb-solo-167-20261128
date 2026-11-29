"""Procedural thin-film trim-resistor card photographs for end-to-end exercises.

The material image shows a resistor network of dark film segments between
soldering pads, each segment carrying trim necks and neighbouring permission
imprints.  Two aligned finished-part repeats cover the correct order and a
faulty part with a wrong cut and a missing photograph patch.
"""
from datetime import datetime, timedelta, timezone

import numpy as np

from .frame import Frame, Scene


TRIM_SOURCE = "filmbench-trim-card-r1-native-v1"
TRIM_LABEL = "K-7 · Thin-film trim resistor card"
WIDTH, HEIGHT = 420, 300
BASE = 220.0
FILM = 38.0
NOISE = 0.8

PADS = {
    "P1": (60, 80), "P2": (360, 80), "P3": (60, 220), "P4": (360, 220),
    "P5": (210, 80), "P6": (210, 220),
}
SEGMENT_PATHS = {
    "S1": [(60, 80), (360, 80)],
    "S2": [(60, 220), (360, 220)],
    "S3": [(60, 80), (60, 220)],
    "S4": [(360, 80), (360, 220)],
    "S5": [(210, 80), (210, 220)],
    "S6": [(135, 80), (135, 150), (210, 150)],
    "S7": [(210, 150), (285, 150), (285, 220)],
    "S8": [(210, 220), (285, 220)],
}
NECKS = {
    "S1": [("S1A", (180, 80), (180, 64))],
    "S2": [("S2A", (300, 220), (300, 236))],
    "S3": [("S3A", (60, 120), (44, 120))],
    "S4": [("S4A", (360, 120), (376, 120))],
    "S5": [("S5A", (210, 115), (194, 115)), ("S5B", (210, 190), (226, 190))],
    "S6": [("S6A", (135, 115), (119, 115))],
    "S7": [("S7A", (285, 180), (301, 180))],
    "S8": [("S8A", (235, 220), (235, 236)), ("S8B", (260, 220), (260, 236))],
}
SEGMENT_OHM = {"S1": 100, "S2": 100, "S3": 50, "S4": 50, "S5": 100,
               "S6": 100, "S7": 100, "S8": 60}
MARKS = [
    {"id": "M1", "necks": ["S3A", "S6A"]},
    {"id": "M2", "necks": ["S4A"]},
]
WITNESSES = [
    {"id": "W1", "original_xy": [100, 80]},
    {"id": "W2", "original_xy": [150, 220]},
]
MARK_RECTS = [
    (30, 96, 128, 138),
    (340, 96, 384, 146),
]
# S8A is already open on the delivered material; S8B and S2A carry no permission imprint.
MATERIAL_OPEN = {"S8A"}
NO_PERMISSION = {"S8B", "S2A"}
VALID_GAP = (282, 176, 14, 10)
# Both candidate openings give 100 Ω on R1, 100 Ω on R3 and an open R6-P3 path.
READING_WINDOWS = [
    {"id": "R1", "pads": ["P1", "P2"], "minimum": 95, "maximum": 105},
    {"id": "R2", "pads": ["P6", "P3"], "open_circuit": True},
    {"id": "R3", "pads": ["P1", "P5"], "minimum": 95, "maximum": 105},
]


def trim_card(reading_windows):
    segments = []
    for sid, path in SEGMENT_PATHS.items():
        segments.append({
            "id": sid, "pads": _pads_for(sid), "ohms": SEGMENT_OHM[sid],
            "necks": [
                {"id": nid, "original_xy": list(xy), "permission_xy": list(p)}
                for nid, xy, p in NECKS[sid]
            ],
        })
    readings = []
    for row in reading_windows:
        entry = {"id": row["id"], "pads": row["pads"]}
        if row.get("open_circuit"):
            entry["open_circuit"] = True
        else:
            entry["minimum"] = row["minimum"]
            entry["maximum"] = row["maximum"]
        readings.append(entry)
    return {
        "revision": "TRIM-R1",
        "pads": list(PADS), "segments": segments, "marks": [dict(mark) for mark in MARKS],
        "readings": readings, "witnesses": [dict(item) for item in WITNESSES],
    }


def _pads_for(sid):
    return {
        "S1": ["P1", "P2"], "S2": ["P3", "P4"], "S3": ["P1", "P3"],
        "S4": ["P2", "P4"], "S5": ["P5", "P6"], "S6": ["P1", "P5"],
        "S7": ["P6", "P4"], "S8": ["P6", "P4"],
    }[sid]


def _stroke_line(grid, start, end, half):
    y0, x0 = start[1], start[0]
    y1, x1 = end[1], end[0]
    steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    for step in range(steps + 1):
        fraction = step / steps
        cx = x0 + (x1 - x0) * fraction
        cy = y0 + (y1 - y0) * fraction
        grid[max(0, int(round(cy)) - half):int(round(cy)) + half + 1,
             max(0, int(round(cx)) - half):int(round(cx)) + half + 1] = True


def _stroke_path(grid, points, half=1):
    for start, end in zip(points, points[1:], strict=False):
        _stroke_line(grid, start, end, half)


def _square(grid, centre, half):
    x, y = centre
    grid[y - half:y + half + 1, x - half:x + half + 1] = True


def _rectangle_outline(grid, bounds):
    left, top, right, bottom = bounds
    grid[top:bottom + 1, left:left + 2] = True
    grid[top:bottom + 1, right - 1:right + 1] = True
    grid[top:top + 2, left:right + 1] = True
    grid[bottom - 1:bottom + 1, left:right + 1] = True


def build_trim_image(open_necks, *, flawed_support=False, seed=771):
    rng = np.random.default_rng(seed)
    base = np.full((HEIGHT, WIDTH), BASE)
    base += rng.normal(0, NOISE, size=(HEIGHT, WIDTH))
    film_grid = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for sid, path in SEGMENT_PATHS.items():
        _stroke_path(film_grid, path)
    for name, xy in PADS.items():
        _square(film_grid, xy, 6)
    for sid, necks in NECKS.items():
        for nid, xy, permission in necks:
            if nid not in NO_PERMISSION:
                _square(film_grid, permission, 2)
    for witness in WITNESSES:
        _square(film_grid, tuple(witness["original_xy"]), 2)
    for bounds in MARK_RECTS:
        _rectangle_outline(film_grid, bounds)

    gap_grid = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for nid in open_necks:
        xy = next(neck[1] for row in NECKS.values() for neck in row if neck[0] == nid)
        _square(gap_grid, xy, 2)

    film_grid &= ~gap_grid
    base[film_grid] = FILM + rng.normal(0, NOISE, size=int(film_grid.sum()))
    channels = np.stack([base * 0.985, base, base * 1.01 + 1.0], axis=-1)
    rgb = np.rint(np.clip(channels, 0, 255)).astype(np.uint8)
    valid = np.ones((HEIGHT, WIDTH), dtype=bool)
    if flawed_support:
        left, top, width, height = VALID_GAP
        valid[top:top + height, left:left + width] = False
    return rgb, valid


def trim_frames():
    t = datetime(2026, 11, 29, 7, 0, tzinfo=timezone.utc)
    names = (
        ("K-7 · Original trim card material", "coat-original", "reflected", sorted(MATERIAL_OPEN), False),
        ("K-7 · Correct finished-part repeat", "coat-repeat", "reflected",
         sorted(MATERIAL_OPEN | {"S4A", "S5A", "S7A"}), False),
        ("K-7 · Faulty finished-part repeat", "coat-repeat", "reflected",
         sorted(MATERIAL_OPEN | {"S3A", "S5A", "S7A"}), True),
    )
    result = []
    for n, (name, kind, mode, open_necks, flawed) in enumerate(names):
        rgb, valid = build_trim_image(open_necks, flawed_support=flawed, seed=771 + n)
        scene = Scene.read({
            "name": name, "captured_at": (t + timedelta(minutes=7 * n)).isoformat(),
            "orientation": "upright", "light_mode": mode,
            "instrument": "Synthetic thin coating photo stand",
            "specimen_kind": kind, "specimen_part": "film-window", "mm_per_pixel": .02,
            "notes": "Procedural trim resistor card with neck, permission, mark and witness geometry.",
        }, synthetic=True)
        result.append(Frame(rgb, valid, scene))
    return result


def trim_workspace_payload():
    return {
        "source": TRIM_SOURCE, "title": TRIM_LABEL,
        "location": "Synthetic thin-film resistor trim card",
        "card": trim_card(READING_WINDOWS),
        "example_params": {
            "card": trim_card(READING_WINDOWS),
            "surface_maximum": .18, "bright_minimum": .55,
            "neck_window_px": 2, "permission_window_px": 2, "witness_radius_px": 1,
        },
    }
