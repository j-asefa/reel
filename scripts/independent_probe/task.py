"""Closed lexical generator and exact parser for the structured-extraction task.

Input  : ``Request: <shipping request>\nJSON:``
Answer : ``{"city":"<city>","priority":"normal|urgent"}`` then the model end token.

Splits are by whole template family and by entity combination (destination city, distractor
city, priority), not by random rows. Training uses TRAIN_FAMILIES and combinations hashed into
the train partition; the held-out generations and the probes use disjoint families and
combinations; development (seed 999) uses its own excluded families. No LLM labels anything.
"""
from __future__ import annotations

import hashlib
import json
import random
from typing import Optional

CITIES = ["Lisbon", "Osaka", "Denver", "Nairobi", "Hamburg", "Lima", "Oslo", "Perth", "Cairo", "Seoul", "Dublin",
          "Austin", "Kyoto", "Accra", "Bergen", "Quito", "Tunis", "Porto", "Hanoi", "Malmo", "Dakar", "Riga",
          "Split", "Cusco"]
PRIORITIES = ("normal", "urgent")

# Urgency wording. `kind` is the construction type used to balance probes.
URGENT = ["urgent", "a rush order", "time-critical", "needed as soon as possible", "top priority"]
NORMAL = ["standard", "routine", "not urgent", "no rush at all", "whenever it arrives"]
NEG_URGENT = ["not a routine order", "definitely not standard", "no way this is a low-priority parcel",
              "not something that can wait"]                      # negated normal wording => urgent
NEG_NORMAL = ["not urgent", "not time-critical", "no need to rush it", "nothing about this is a rush"]  # => normal
DISTRACTOR_ROLES = ["billed from", "returned from last month to", "packed at the depot in", "the sender lives in",
                    "our warehouse in", "the invoice was issued in"]

# A template is a list of clauses in a fixed order; "{C}" destination, "{U}" urgency phrase,
# "{D}" distractor sentence (may be empty). Families are the unit of splitting.
FAMILIES = {
    "f01": "Please ship the parcel to {C}. Delivery: {U}. {D}",
    "f02": "{U}: send this package to {C}. {D}",
    "f03": "Hi team, {D}This one goes to {C} and is {U}.",
    "f04": "Order for {C} - {U}. {D}",
    "f05": "Could you deliver my order to {C}? It is {U}. {D}",
    "f06": "{D}Destination {C}; handling {U}.",
    "f07": "Dispatch to {C} please, priority-wise it is {U}. {D}",
    "f08": "Customer note: {U}. Address city: {C}. {D}",
    "f09": "We need this moved to {C}, and it is {U}. {D}",
    "f10": "Shipment request. {D}Deliver in {C}. Speed: {U}.",
    "f11": "Hello, the goods are for {C}; consider the job {U}. {D}",
    "f12": "{D}Final stop is {C}, status {U}.",
    "f13": "Kindly route the box to {C}. Note that it is {U}. {D}",
    "f14": "{U} delivery wanted at {C}. {D}",
    "f15": "Receiver is based in {C}; the request is {U}. {D}",
    "f16": "Add a job: to {C}, {U}. {D}",
    "f17": "For {C}: the shipment is {U}. {D}",
    "f18": "Pick up and take to {C}. Timing is {U}. {D}",
    "f19": "{D}Send it over to {C}; please treat it as {U}.",
    "f20": "Booking: destination {C}, urgency {U}. {D}",
}
FAMILY_ROLE = {"train": [f"f{i:02d}" for i in range(1, 13)],
               "heldout": ["f13", "f14", "f15", "f16"],
               "probe": ["f17", "f18"],
               "dev": ["f19", "f20"]}                              # dev families are excluded from all else


def _bucket(*parts) -> str:
    """Stable partition of an entity combination: 'train', 'heldout', 'probe' or 'dev'."""
    h = int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "heldout" if h < 82 else "probe" if h < 92 else "dev"


def combo_role(city: str, distractor: Optional[str], priority: str) -> str:
    return _bucket(city, distractor or "-", priority)


def request(city: str, priority: str, family: str, kind: str, distractor: Optional[str], rng: random.Random) -> str:
    """One request. kind: plain | distractor | negation."""
    if kind == "negation":
        phrase = rng.choice(NEG_URGENT if priority == "urgent" else NEG_NORMAL)
    else:
        phrase = rng.choice(URGENT if priority == "urgent" else NORMAL)
    d = ""
    if kind == "distractor" and distractor:
        d = f"Note: {rng.choice(DISTRACTOR_ROLES)} {distractor}, not the destination. "
        d = d[0].upper() + d[1:] if FAMILIES[family].startswith("{D}") else d
    text = FAMILIES[family].format(C=city, U=phrase, D=d).strip()
    return " ".join(text.split())


def answer(city: str, priority: str) -> str:
    return json.dumps({"city": city, "priority": priority}, separators=(",", ":"))


def prompt(req: str) -> str:
    return f"Request: {req}\nJSON:"


def parse(text: str) -> Optional[dict]:
    """Exact parser: the generation up to the first end token or newline must be exactly one JSON
    object with the two fields and no extra keys; anything else is not valid."""
    s = text.strip().split("<|im_end|>")[0].strip()
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    if not isinstance(obj, dict) or set(obj) != {"city", "priority"}:
        return None
    if obj["priority"] not in PRIORITIES or not isinstance(obj["city"], str):
        return None
    return obj


def score(text: str, city: str, priority: str, eos: str = "<|im_end|>") -> dict:
    """Per-generation ground truth: valid JSON, exact field matches and the stopping rate (the end
    token immediately after a valid JSON object, nothing between)."""
    obj = parse(text)
    stripped = text.lstrip()
    end = stripped.find(eos)
    stopped = False
    if end > 0 and parse(stripped[:end]) is not None:
        stopped = stripped[end:].startswith(eos)
    return {"valid": obj is not None, "city": bool(obj and obj["city"] == city),
            "priority": bool(obj and obj["priority"] == priority),
            "exact": bool(obj and obj["city"] == city and obj["priority"] == priority), "stopped": stopped}


def _combos(role: str):
    out = []
    for c in CITIES:
        for p in PRIORITIES:
            out.append((c, None, p))
            for d in CITIES:
                if d != c:
                    out.append((c, d, p))
    return [x for x in out if combo_role(*x) == role]


def _balanced(role: str, families: list, n: int, rng: random.Random, kinds=("plain", "distractor", "negation")):
    """n examples balanced over cities and priorities, shuffled, drawing entity combinations from `role`."""
    by_cp = {}
    for c, d, p in _combos(role):
        by_cp.setdefault((c, p), []).append((c, d, p))
    keys = [(c, p) for c in CITIES for p in PRIORITIES if (c, p) in by_cp]
    rows, seen = [], set()
    for i in range(n):
        c, p = keys[i % len(keys)]
        kind = kinds[(i // len(keys)) % len(kinds)] if len(kinds) > 1 else kinds[0]
        pool = [x for x in by_cp[(c, p)] if (x[1] is None) == (kind != "distractor")] or by_cp[(c, p)]
        for attempt in range(200):                       # no duplicate request strings inside a set
            cc, d, pp = rng.choice(pool)
            fam = rng.choice(families)
            text = request(cc, pp, fam, kind, d, rng)
            if text not in seen:
                break
        else:
            raise RuntimeError(f"cannot generate {n} unique requests for role {role}")
        seen.add(text)
        rows.append({"request": text, "city": cc, "priority": pp, "family": fam, "kind": kind, "distractor": d})
    rng.shuffle(rows)
    return rows


def training_set(seed: int, n: int = 4096) -> list:
    return _balanced("train", FAMILY_ROLE["train"], n, random.Random(f"train-{seed}"))


def heldout_set(n: int = 200) -> list:
    return _balanced("heldout", FAMILY_ROLE["heldout"], n, random.Random("heldout"))


def probe_pool(n: int = 24 * 4) -> list:
    return _balanced("probe", FAMILY_ROLE["probe"], n, random.Random("probe-pool"))


def dev_set(n_train: int = 256, n_heldout: int = 40) -> dict:
    rng = random.Random("dev-999")
    return {"train": _balanced("dev", FAMILY_ROLE["train"], n_train, rng),    # dev entities, train templates
            "heldout": _balanced("dev", FAMILY_ROLE["dev"], n_heldout, rng)}   # excluded templates


def sha256(rows) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def audit(seed: int) -> dict:
    """Disjointness and duplicate audit for one seed's data. Raises AssertionError on any violation."""
    train, held, pool = training_set(seed), heldout_set(), probe_pool()
    key = lambda r: r["request"]
    combo = lambda r: (r["city"], r["distractor"], r["priority"])
    tr, he, pr = {key(r) for r in train}, {key(r) for r in held}, {key(r) for r in pool}
    assert not tr & he and not tr & pr and not he & pr, "request strings shared between sets"
    assert {r["family"] for r in train} <= set(FAMILY_ROLE["train"])
    assert {r["family"] for r in held} <= set(FAMILY_ROLE["heldout"])
    assert {r["family"] for r in pool} <= set(FAMILY_ROLE["probe"])
    assert not {combo(r) for r in train} & {combo(r) for r in held}, "entity combinations shared"
    assert not {combo(r) for r in train} & {combo(r) for r in pool}
    assert not {combo(r) for r in held} & {combo(r) for r in pool}
    assert len(held) == len({key(r) for r in held}), "duplicate held-out requests"
    counts = {"cities": {c: sum(r["city"] == c for r in train) for c in CITIES},
              "priorities": {p: sum(r["priority"] == p for r in train) for p in PRIORITIES}}
    assert max(counts["cities"].values()) - min(counts["cities"].values()) <= 2 * len(PRIORITIES) * 3, counts
    assert abs(counts["priorities"]["normal"] - counts["priorities"]["urgent"]) <= 8, counts
    return {"seed": seed, "train_unique_requests": len(tr), "train_rows": len(train), "heldout": len(held),
            "train_sha256": sha256(train), "heldout_sha256": sha256(held), "probe_pool_sha256": sha256(pool),
            "priority_counts": counts["priorities"]}
