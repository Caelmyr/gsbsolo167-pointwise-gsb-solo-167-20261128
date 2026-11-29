"""Native thin-film trim-card order planning and finished-part repeat verification.

A trim card describes film segments between soldering pads.  Each segment carries
one or more trim necks at fixed original coordinates, with a neighbouring
permission spot that has to show a dark factory imprint before that neck may be
cut.  The source material photograph decides whether a neck is still covered by
dark conducting film or already shows the bright open substrate; an open neck
can never be repaired.  Legal cut combinations are enumerated as resistor
networks and checked against every external pad-pair reading window at once.
"""

import numpy as np

from .colour import luminance_from_frame
from .coating import dark_threshold, high_threshold
from .spatial import image_points
from .values import InputError, integer, mapping, point, rounded, sequence, text_value, value_range


PLAN_BUDGET = 100_000
MIN_WINDOW_PIXELS = 5
MAX_PADS = 40
MAX_SEGMENTS = 60
MAX_NECKS = 120
MAX_READINGS = 12


def _identity(value, label, length=12):
    if not isinstance(value, str) or not value.strip() or len(value) > length:
        raise InputError(f"{label} must be text of up to {length} characters.")
    return value.strip()


def _window_mask(shape, xy, half):
    height, width = shape
    x, y = xy
    mask = np.zeros(shape, dtype=bool)
    x0, x1 = max(0, x - half), min(width - 1, x + half)
    y0, y1 = max(0, y - half), min(height - 1, y + half)
    mask[y0 : y1 + 1, x0 : x1 + 1] = True
    return mask


def _median_light(light, valid, mask):
    samples = light[mask & valid]
    if len(samples) < MIN_WINDOW_PIXELS:
        return None, int(len(samples))
    return float(np.median(samples)), int(len(samples))


def _parse_card(card, shape):
    card = mapping(card, "Trim card")
    revision = text_value(card.get("revision", ""), "Card revision", 40)

    raw_pads = sequence(card.get("pads"), "Card pads", 2, MAX_PADS)
    pads = []
    for value in raw_pads:
        name = _identity(value, "Pad name", 12)
        if name in pads:
            raise InputError("Pad names must be unique.")
        pads.append(name)
    pad_set = set(pads)

    segments = []
    neck_order = []
    all_points = []
    for row in sequence(card.get("segments"), "Card segments", 1, MAX_SEGMENTS):
        item = mapping(row, "Card segment")
        sid = _identity(item.get("id"), "Segment id", 12)
        if any(segment["id"] == sid for segment in segments):
            raise InputError("Segment ids must be unique.")
        ends = sequence(item.get("pads"), "Segment pads", 2, 2)
        start = _identity(ends[0], "Segment pad", 12)
        finish = _identity(ends[1], "Segment pad", 12)
        if start == finish or start not in pad_set or finish not in pad_set:
            raise InputError(f"Segment {sid} must join two different named pads.")
        ohms = value_range(item.get("ohms"), f"Segment {sid} resistance", 1e-4, 1e9)
        necks = []
        for neck_row in sequence(item.get("necks"), f"Segment {sid} necks", 1, 12):
            neck = mapping(neck_row, "Trim neck")
            nid = _identity(neck.get("id"), "Neck id", 12)
            if nid in neck_order:
                raise InputError(f"Neck id {nid} is used more than once.")
            nxy = [rounded(v, 3) for v in point(neck.get("original_xy"), f"Neck {nid} original position")]
            pxy = [rounded(v, 3) for v in point(neck.get("permission_xy"), f"Neck {nid} permission position")]
            if abs(nxy[0] - pxy[0]) < 1 and abs(nxy[1] - pxy[1]) < 1:
                raise InputError(f"Neck {nid} needs a permission position separate from its neck centre.")
            record = {"id": nid, "original_xy": nxy, "permission_xy": pxy}
            necks.append(record)
            neck_order.append(nid)
            all_points.extend((nxy, pxy))
        segments.append({"id": sid, "pads": [start, finish], "ohms": float(ohms), "necks": necks})
    if len(neck_order) > MAX_NECKS:
        raise InputError(f"A trim card can contain at most {MAX_NECKS} necks.")

    neck_lookup = {neck["id"]: neck for segment in segments for neck in segment["necks"]}

    marks = []
    for mark_row in sequence(card.get("marks"), "Factory marks", 2, 2):
        mark = mapping(mark_row, "Factory mark")
        mid = _identity(mark.get("id"), "Factory mark id", 12)
        if any(existing["id"] == mid for existing in marks):
            raise InputError("Factory mark ids must be unique.")
        crossed = sequence(mark.get("necks"), f"Factory mark {mid} necks", 1, len(neck_order))
        members = []
        for value in crossed:
            nid = _identity(value, "Factory mark neck", 12)
            if nid not in neck_lookup or nid in members:
                raise InputError(f"Factory mark {mid} references an unknown or repeated neck.")
            members.append(nid)
        marks.append({"id": mid, "necks": members})

    readings = []
    for reading_row in sequence(card.get("readings"), "External pad readings", 1, MAX_READINGS):
        reading = mapping(reading_row, "External pad reading")
        rid = _identity(reading.get("id"), "Reading id", 12)
        if any(existing["id"] == rid for existing in readings):
            raise InputError("Reading ids must be unique.")
        ends = sequence(reading.get("pads"), f"Reading {rid} pads", 2, 2)
        start = _identity(ends[0], "Reading pad", 12)
        finish = _identity(ends[1], "Reading pad", 12)
        if start == finish or start not in pad_set or finish not in pad_set:
            raise InputError(f"Reading {rid} must name two different external pads.")
        entry = {"id": rid, "pads": [start, finish]}
        if reading.get("open_circuit") is True:
            entry["open_circuit"] = True
        else:
            low = value_range(reading.get("minimum"), f"Reading {rid} minimum ohms", 1e-4, 1e9)
            high = value_range(reading.get("maximum"), f"Reading {rid} maximum ohms", low, 1e9)
            entry.update({"open_circuit": False, "minimum": float(low), "maximum": float(high)})
        readings.append(entry)

    witnesses = []
    for witness_row in sequence(card.get("witnesses"), "Film-face witness points", 2, 2):
        witness = mapping(witness_row, "Film-face witness")
        wid = _identity(witness.get("id"), "Witness id", 12)
        if any(existing["id"] == wid for existing in witnesses):
            raise InputError("Witness ids must be unique.")
        xy = [rounded(v, 3) for v in point(witness.get("original_xy"), f"Witness {wid} position")]
        witnesses.append({"id": wid, "original_xy": xy})
        all_points.append(xy)

    image_points(all_points, shape, "Trim card coordinate", 2, 2 * MAX_NECKS + 40)
    return {
        "revision": revision, "pads": pads, "segments": segments, "marks": marks,
        "readings": readings, "witnesses": witnesses,
    }


def _equivalent_resistance(closed_segments, pad_index, source, sink):
    """Equivalent ohms between two pads with every other pad floating."""
    nodes = len(pad_index)
    adjacency = {i: set() for i in range(nodes)}
    for start, finish, _ in closed_segments:
        adjacency[start].add(finish)
        adjacency[finish].add(start)
    seen = {source}
    stack = [source]
    while stack:
        node = stack.pop()
        for neighbour in adjacency[node]:
            if neighbour not in seen:
                seen.add(neighbour)
                stack.append(neighbour)
    if sink not in seen:
        return float("inf")
    matrix = np.zeros((nodes, nodes))
    for start, finish, ohms in closed_segments:
        conductance = 1.0 / ohms
        matrix[start, start] += conductance
        matrix[finish, finish] += conductance
        matrix[start, finish] -= conductance
        matrix[finish, start] -= conductance
    keep = [node for node in seen if node != sink]
    reduced = matrix[np.ix_(keep, keep)]
    rhs = np.zeros(len(keep))
    rhs[keep.index(source)] = 1.0
    voltages = np.linalg.solve(reduced, rhs)
    return float(voltages[keep.index(source)])


def _reading_passes(ohms, reading):
    if reading["open_circuit"]:
        return not np.isfinite(ohms)
    return np.isfinite(ohms) and reading["minimum"] <= ohms <= reading["maximum"]


def _target_text(reading):
    if reading["open_circuit"]:
        return "open circuit"
    return f"{reading['minimum']:g}–{reading['maximum']:g} Ω"


def _enumerate_plans(card, neck_state, permission_dark, pad_index):
    """Return every legal cut combination with its measured reading values."""
    options = []
    already_open_segment = set()
    for segment in card["segments"]:
        # A bright substrate at any neck means the segment is already open; open necks can never be restored.
        if any(neck_state[neck["id"]] == "open" for neck in segment["necks"]):
            already_open_segment.add(segment["id"])
            options.append([None])
            continue
        choices = [None]
        for neck in segment["necks"]:
            if neck_state[neck["id"]] == "conducting" and permission_dark[neck["id"]]:
                choices.append(neck["id"])
        options.append(choices)

    combinations = 1
    for choices in options:
        combinations *= len(choices)
    if combinations > PLAN_BUDGET:
        raise InputError(
            f"This trim card has {combinations} legal cut combinations, above the {PLAN_BUDGET} limit. "
            "Split the card into smaller work sections."
        )

    neck_segment = {neck["id"]: segment["id"] for segment in card["segments"] for neck in segment["necks"]}
    plans = []
    chosen = [None] * len(card["segments"])

    def evaluate():
        cuts = {neck for neck in chosen if neck}
        open_segments = set(already_open_segment)
        open_segments.update(neck_segment[neck] for neck in cuts)
        closed = [
            (pad_index[segment["pads"][0]], pad_index[segment["pads"][1]], segment["ohms"])
            for segment in card["segments"] if segment["id"] not in open_segments
        ]
        values = {}
        for reading in card["readings"]:
            values[reading["id"]] = _equivalent_resistance(
                closed, pad_index, pad_index[reading["pads"][0]], pad_index[reading["pads"][1]]
            )
        preserved = set()
        for mark in card["marks"]:
            if all(neck_segment[nid] not in open_segments for nid in mark["necks"]):
                preserved.add(mark["id"])
        plans.append({
            "cuts": tuple(sorted(cuts)), "cut_count": len(cuts),
            "preserved": preserved, "values": values,
        })

    def search(position):
        if position == len(options):
            evaluate()
            return
        for choice in options[position]:
            chosen[position] = choice
            search(position + 1)

    search(0)
    return plans, already_open_segment


def _plan_rank(plan):
    return plan["cut_count"], plan["cuts"]


def _reading_rows(card, values):
    rows = []
    for reading in card["readings"]:
        ohms = values[reading["id"]]
        rows.append({
            "reading": reading["id"], "pads": reading["pads"], "required_window": _target_text(reading),
            "computed_ohm": rounded(ohms, 4) if np.isfinite(ohms) else None,
            "open_circuit": reading["open_circuit"], "passes": _reading_passes(ohms, reading),
        })
    return rows


def _infeasible_text(card, plans, unpreservable):
    messages = [f"Card revision {card['revision']} cannot produce this part from the photographed material."]
    for reading in card["readings"]:
        values = [plan["values"][reading["id"]] for plan in plans]
        finite = [value for value in values if np.isfinite(value)]
        achievable = (
            f"{min(finite):g}–{max(finite):g} Ω" if finite else "open circuit for every legal plan"
        )
        if not any(_reading_passes(value, reading) for value in values):
            messages.append(
                f"Reading {reading['id']} between {reading['pads'][0]} and {reading['pads'][1]} needs "
                f"{_target_text(reading)} but legal plans only give {achievable}."
            )
    if unpreservable:
        messages.append("Factory mark(s) " + ", ".join(sorted(unpreservable)) + " cross an already-open neck and can never remain intact.")
    return " ".join(messages)


def trim_order_ledger(frame, params):
    low = dark_threshold(params)
    high = high_threshold(params)
    neck_half = integer(params.get("neck_window_px", 2), "Neck window half-size", 1, 6)
    permission_half = integer(params.get("permission_window_px", 2), "Permission window half-size", 1, 6)
    witness_radius = integer(params.get("witness_radius_px", 1), "Witness sampling radius", 0, 8)
    card = _parse_card(params.get("card"), frame.shape)
    light, valid = luminance_from_frame(frame)
    pad_index = {name: i for i, name in enumerate(card["pads"])}

    neck_state = {}
    neck_light = {}
    neck_masks = {}
    for segment in card["segments"]:
        for neck in segment["necks"]:
            xy = tuple(int(round(v)) for v in neck["original_xy"])
            mask = _window_mask(frame.shape, xy, neck_half)
            median, count = _median_light(light, valid, mask)
            neck_masks[neck["id"]] = mask
            if median is None:
                raise InputError(
                    f"The source photograph does not cover neck {neck['id']} at {list(xy)}; an order cannot be opened."
                )
            if median <= low:
                state = "conducting"
            elif median >= high:
                state = "open"
            else:
                raise InputError(
                    f"Neck {neck['id']} median light {median:.3f} is neither dark film (≤ {low:g}) nor bright "
                    f"substrate (≥ {high:g}). Reshoot the material before opening an order."
                )
            neck_state[neck["id"]] = state
            neck_light[neck["id"]] = rounded(median, 6)

    permission_dark = {}
    permission_light = {}
    permission_missing = {}
    permission_masks = {}
    for segment in card["segments"]:
        for neck in segment["necks"]:
            xy = tuple(int(round(v)) for v in neck["permission_xy"])
            mask = _window_mask(frame.shape, xy, permission_half)
            median, count = _median_light(light, valid, mask)
            permission_masks[neck["id"]] = mask
            permission_missing[neck["id"]] = median is None
            permission_dark[neck["id"]] = median is not None and median <= low
            permission_light[neck["id"]] = rounded(median, 6) if median is not None else None

    plans, already_open_segment = _enumerate_plans(card, neck_state, permission_dark, pad_index)
    neck_segment = {neck["id"]: segment["id"] for segment in card["segments"] for neck in segment["necks"]}
    unpreservable = {
        mark["id"] for mark in card["marks"]
        if any(neck_segment[nid] in already_open_segment for nid in mark["necks"])
    }
    feasible = [plan for plan in plans if all(_reading_passes(plan["values"][r["id"]], r) for r in card["readings"])]
    if not feasible:
        raise InputError(_infeasible_text(card, plans, unpreservable))

    def best_of(group):
        return min(group, key=_plan_rank) if group else None

    both = [plan for plan in feasible if len(plan["preserved"]) == 2]
    preserve = {
        mark["id"]: [plan for plan in feasible if mark["id"] in plan["preserved"]]
        for mark in card["marks"]
    }
    candidates = []
    chosen_plan = None
    requires_choice = False
    if both:
        chosen_plan = best_of(both)
        outcome = "both factory marks preserved"
    else:
        first = best_of(preserve[card["marks"][0]["id"]])
        second = best_of(preserve[card["marks"][1]["id"]])
        if first is not None and second is not None:
            candidates = [
                {"plan_id": f"preserve-{card['marks'][0]['id']}", "plan": first},
                {"plan_id": f"preserve-{card['marks'][1]['id']}", "plan": second},
            ]
            requested = params.get("chosen_plan")
            requires_choice = True
            if isinstance(requested, str) and requested:
                selected = next((row for row in candidates if row["plan_id"] == requested), None)
                if selected is None:
                    raise InputError(
                        "Choose one of the offered plans: " + ", ".join(row["plan_id"] for row in candidates) + "."
                    )
                chosen_plan = selected["plan"]
                outcome = f"factory mark {selected['plan_id'].split('-', 1)[1]} preserved"
                requires_choice = False
            else:
                outcome = "choice pending between two single-mark plans"
        elif first is not None or second is not None:
            chosen_plan = first or second
            kept = card["marks"][0]["id"] if first is not None else card["marks"][1]["id"]
            outcome = f"only factory mark {kept} has a legal cut plan"
        else:
            chosen_plan = best_of(feasible)
            outcome = "no factory mark can remain intact"

    if chosen_plan is None:
        displayed_plan = candidates[0]["plan"]
        decision = {
            "usable": False, "requires_choice": True,
            "reason": "Two different factory marks can be preserved, but no single legal plan keeps both. "
                      "Review the two candidate openings and choose one with Save finding.",
        }
    else:
        displayed_plan = chosen_plan
        decision = {
            "usable": True, "requires_choice": requires_choice,
            "reason": "The order lists only cuts at original neck positions whose permission spot carries a dark imprint.",
        }
    decision["outcome"] = outcome
    if unpreservable:
        decision["unpreservable_marks"] = sorted(unpreservable)

    cut_necks = set(displayed_plan["cuts"])
    required_state = {
        neck["id"]: ("open" if neck["id"] in cut_necks or neck_state[neck["id"]] == "open" else "conducting")
        for segment in card["segments"] for neck in segment["necks"]
    }

    neck_rows = []
    for segment in card["segments"]:
        for neck in segment["necks"]:
            nid = neck["id"]
            neck_rows.append({
                "neck": nid, "segment": segment["id"], "original_xy": neck["original_xy"],
                "permission_xy": neck["permission_xy"], "observed_state": neck_state[nid],
                "neck_median_light": neck_light[nid], "permission_dark_imprint": permission_dark[nid],
                "permission_median_light": permission_light[nid],
                "permission_photo_missing": permission_missing[nid],
                "cuttable": neck_state[nid] == "conducting" and permission_dark[nid],
                "planned_cut": nid in cut_necks, "required_state": required_state[nid],
            })

    segment_rows = []
    for segment in card["segments"]:
        sid = segment["id"]
        observed = "open" if sid in already_open_segment else "conducting"
        cut = next((nid for nid in displayed_plan["cuts"] if neck_segment[nid] == sid), None)
        segment_rows.append({
            "segment": sid, "pads": segment["pads"], "full_segment_ohm": rounded(segment["ohms"], 4),
            "observed_state": observed, "cut_neck": cut,
            "final_state": "open" if sid in already_open_segment or cut else "conducting",
        })

    reading_rows = _reading_rows(card, displayed_plan["values"])

    candidate_cuts = []
    candidate_readings = []
    offered = candidates or ([{"plan_id": "selected-plan", "plan": displayed_plan}])
    for row in offered:
        plan_id, plan = row["plan_id"], row["plan"]
        for nid in plan["cuts"]:
            candidate_cuts.append({"plan_id": plan_id, "neck": nid, "segment": neck_segment[nid]})
        for reading in card["readings"]:
            ohms = plan["values"][reading["id"]]
            candidate_readings.append({
                "plan_id": plan_id, "reading": reading["id"], "pads": reading["pads"],
                "target": _target_text(reading),
                "computed_ohm": rounded(ohms, 4) if np.isfinite(ohms) else None,
                "open_circuit": reading["open_circuit"], "passes": _reading_passes(ohms, reading),
            })

    witness_rows = []
    witness_masks = {}
    for witness in card["witnesses"]:
        x, y = (int(round(v)) for v in witness["original_xy"])
        if not valid[y, x]:
            raise InputError(f"The source photograph does not cover witness {witness['id']} at {[x, y]}.")
        mask = _window_mask(frame.shape, (x, y), witness_radius)
        witness_masks[witness["id"]] = mask
        median, _ = _median_light(light, valid, mask)
        witness_rows.append({
            "witness": witness["id"], "original_xy": witness["original_xy"],
            "measured_original_light": rounded(float(light[y, x]), 6),
            "window_median_light": rounded(median, 6) if median is not None else None,
        })

    neck_union = np.zeros(frame.shape, dtype=bool)
    permission_union = np.zeros(frame.shape, dtype=bool)
    witness_union = np.zeros(frame.shape, dtype=bool)
    open_mask = np.zeros(frame.shape, dtype=bool)
    cut_mask = np.zeros(frame.shape, dtype=bool)
    permission_mask = np.zeros(frame.shape, dtype=bool)
    for nid, mask in neck_masks.items():
        neck_union |= mask
        if neck_state[nid] == "open":
            open_mask |= mask
        if nid in cut_necks:
            cut_mask |= mask
    for nid, mask in permission_masks.items():
        permission_union |= mask
        if permission_dark[nid]:
            permission_mask |= mask
    for mask in witness_masks.values():
        witness_union |= mask
    scope = neck_union | permission_union | witness_union
    measured = scope & valid

    guidance = {
        "grid": list(frame.shape), "scale_mm": frame.metadata.mm_per_pixel,
        "source_mode": frame.metadata.light_mode, "surface_maximum": low, "bright_minimum": high,
        "neck_window_px": neck_half, "permission_window_px": permission_half,
        "witness_radius_px": witness_radius, "card": card,
        "order": {
            "plan_id": (next((c["plan_id"] for c in candidates if c["plan"] is chosen_plan), None)
                       if chosen_plan is not None else None),
            "cut_neck_ids": sorted(displayed_plan["cuts"]) if chosen_plan is not None else [],
            "outcome": outcome, "requires_choice": requires_choice,
            "preserved_marks": sorted(chosen_plan["preserved"]) if chosen_plan is not None else [],
            "unpreservable_marks": sorted(unpreservable),
            "required_neck_state": required_state,
            "readings": card["readings"], "witnesses": card["witnesses"],
        },
    }

    statistics = {
        "segment_count": len(card["segments"]), "neck_count": len(neck_state),
        "already_open_neck_count": sum(state == "open" for state in neck_state.values()),
        "cuttable_neck_count": sum(row["cuttable"] for row in neck_rows),
        "legal_plans_evaluated": len(plans), "feasible_plans": len(feasible),
        "planned_cut_count": len(cut_necks) if chosen_plan is not None else 0,
        "preserved_factory_mark_count": len(chosen_plan["preserved"]) if chosen_plan is not None else 0,
        "unpreservable_factory_mark_count": len(unpreservable),
        "witness_count": len(witness_rows),
    }
    return {
        "title": "Coating trim order ledger", "revision": card["revision"],
        "annotation": [neck["original_xy"] for segment in card["segments"] for neck in segment["necks"]],
        "statistics": statistics, "decision": decision, "necks": neck_rows, "segments": segment_rows,
        "readings": reading_rows, "candidate_cuts": candidate_cuts, "candidate_readings": candidate_readings,
        "witnesses": witness_rows, "factory_marks": card["marks"], "guidance": guidance,
        "legend": "Plans actual cuts at original neck positions from the material photo and checks every pad reading window simultaneously.",
    }, {
        "main": np.where(measured, light, np.nan), "support": measured, "selection": cut_mask,
        "already_open": open_mask, "permission": permission_mask, "witness": witness_union,
        "uncertain": scope & ~valid,
    }


def _saved_geometry(frame, guide):
    value = mapping(guide, "Saved trim order")
    spacing = value_range(value.get("scale_mm"), "Original detector scale", .001, 10)
    if value.get("grid") != list(frame.shape) or abs(spacing / frame.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use an aligned finished-part image on the original detector grid and spacing.")
    return value


def trim_order_repeat(frame, params):
    guide = _saved_geometry(frame, params.get("trim_order_finding"))
    card = mapping(guide.get("card"), "Saved trim card")
    order = mapping(guide.get("order"), "Saved trim order")
    low = value_range(guide.get("surface_maximum", .18), "Dark-film light limit", .01, .9)
    high = value_range(guide.get("bright_minimum", .55), "Bright-substrate light limit", low + .01, .97)
    neck_half = integer(guide.get("neck_window_px", 2), "Saved neck window half-size", 1, 6)
    permission_half = integer(guide.get("permission_window_px", 2), "Saved permission window half-size", 1, 6)
    witness_radius = integer(guide.get("witness_radius_px", 1), "Saved witness sampling radius", 0, 8)
    required_state = mapping(order.get("required_neck_state"), "Saved required neck states")
    light, valid = luminance_from_frame(frame)

    neck_rows = []
    neck_masks = {}
    issue_masks = {"wrong_cut": np.zeros(frame.shape, dtype=bool),
                   "missing": np.zeros(frame.shape, dtype=bool),
                   "indeterminate": np.zeros(frame.shape, dtype=bool),
                   "open": np.zeros(frame.shape, dtype=bool)}
    wrong_cuts = missing_photos = indeterminate = 0
    for segment in card["segments"]:
        for neck in segment["necks"]:
            nid = neck["id"]
            if nid not in required_state:
                raise InputError(f"Saved order does not state the required condition of neck {nid}.")
            xy = tuple(int(round(v)) for v in neck["original_xy"])
            mask = _window_mask(frame.shape, xy, neck_half)
            neck_masks[nid] = mask
            median, _ = _median_light(light, valid, mask)
            if median is None:
                observed = "missing_photo"
            elif median <= low:
                observed = "conducting"
            elif median >= high:
                observed = "open"
            else:
                observed = "indeterminate"
            issue = None
            if observed == "missing_photo":
                issue = "missing_photo"
                missing_photos += 1
                issue_masks["missing"] |= mask
            elif observed == "indeterminate":
                issue = "indeterminate"
                indeterminate += 1
                issue_masks["indeterminate"] |= mask
            elif observed != required_state[nid]:
                issue = "wrong_cut"
                wrong_cuts += 1
                issue_masks["wrong_cut"] |= mask
            if observed == "open":
                issue_masks["open"] |= mask
            neck_rows.append({
                "neck": nid, "segment": segment["id"], "original_xy": neck["original_xy"],
                "required_state": required_state[nid], "observed_state": observed,
                "neck_median_light": rounded(median, 6) if median is not None else None,
                "agrees": issue is None, "issue": issue,
            })

    witness_rows = []
    witness_union = np.zeros(frame.shape, dtype=bool)
    missing_witnesses = 0
    for witness in order["witnesses"]:
        x, y = (int(round(v)) for v in witness["original_xy"])
        mask = _window_mask(frame.shape, (x, y), witness_radius)
        witness_union |= mask
        point_light = float(light[y, x]) if valid[y, x] else None
        median, _ = _median_light(light, valid, mask)
        missing = point_light is None
        if missing:
            missing_witnesses += 1
        witness_rows.append({
            "witness": witness["id"], "original_xy": witness["original_xy"],
            "measured_original_light": rounded(point_light, 6) if point_light is not None else None,
            "window_median_light": rounded(median, 6) if median is not None else None,
            "photo_missing": missing,
        })

    scope = np.zeros(frame.shape, dtype=bool)
    for mask in neck_masks.values():
        scope |= mask
    scope |= witness_union
    measured = scope & valid
    problems = wrong_cuts + missing_photos + indeterminate + missing_witnesses
    ready = problems == 0
    if ready:
        reason = "Every ordered neck matches its required open or conducting state and both film-face witnesses are photographed."
    else:
        details = []
        if wrong_cuts:
            details.append(f"{wrong_cuts} neck(s) cut differently from the order")
        if missing_photos:
            details.append(f"{missing_photos} neck window(s) missing from the photograph")
        if indeterminate:
            details.append(f"{indeterminate} neck window(s) with indeterminate tone")
        if missing_witnesses:
            details.append(f"{missing_witnesses} missing film-face witness view(s)")
        reason = "Verification blocked: " + "; ".join(details) + "."
    decision = {"usable": ready, "requires_choice": False, "ready_to_verify": ready, "reason": reason}

    reading_rows = []
    for reading in order["readings"]:
        reading_rows.append({
            "reading": reading["id"], "pads": reading["pads"], "required_window": _target_text(reading),
            "open_circuit": reading["open_circuit"],
        })

    return {
        "title": "Coating trim order repeat", "revision": card["revision"],
        "annotation": [neck["original_xy"] for segment in card["segments"] for neck in segment["necks"]],
        "statistics": {
            "neck_count": len(neck_rows), "ordered_open_neck_count": sum(1 for row in neck_rows if row["required_state"] == "open"),
            "wrong_cut_count": wrong_cuts, "missing_neck_photo_count": missing_photos,
            "indeterminate_neck_count": indeterminate, "missing_witness_count": missing_witnesses,
            "witness_count": len(witness_rows), "ready_to_verify": ready,
        },
        "decision": decision, "necks": neck_rows, "readings": reading_rows,
        "witnesses": witness_rows, "factory_marks": card["marks"],
        "legend": "Rechecks each ordered neck at its original coordinate; wrong cuts and missing photographs are reported separately.",
    }, {
        "main": np.where(measured, light, np.nan), "support": measured,
        "selection": issue_masks["wrong_cut"], "already_open": issue_masks["open"],
        "missing": issue_masks["missing"], "uncertain": issue_masks["indeterminate"],
        "witness": witness_union,
    }
