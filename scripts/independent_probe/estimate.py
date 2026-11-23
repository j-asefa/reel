"""Cost estimate from the measured smoke run (see docs/independent-probe-estimate.md).

    python estimate.py MEASURED.json
MEASURED.json: {"price_usd_per_hour", "boot_setup_minutes", "train_seconds_per_run", "probe_seconds_per_run",
"generation_seconds_per_run", "model_load_seconds", "lesion_seconds_per_checkpoint", "judge_usd_per_call"}
"""
from __future__ import annotations

import json
import math
import sys

import spec

TERMINATING_MINUTES = 19          # worst `terminating` time seen on Lambda; billing during it is unknown
LIMIT_MINUTES_PER_RENTAL = 60     # rentguard's shared per-rental cap


def estimate(m: dict, jobs_per_machine: int | None = None) -> dict:
    per_run_s = m["model_load_seconds"] + m["train_seconds_per_run"] + m["probe_seconds_per_run"] + m["generation_seconds_per_run"]
    lesion_s = m["lesion_seconds_per_checkpoint"] * len(spec.LESION_SEEDS)
    total_s = per_run_s * 60 + lesion_s
    usable = LIMIT_MINUTES_PER_RENTAL - m["boot_setup_minutes"] - 6        # finish: copy, verify, request
    n = jobs_per_machine or max(1, int(usable * 60 // per_run_s))
    need_minutes = math.ceil((m["boot_setup_minutes"] + 6 + n * per_run_s / 60) * 1.15)
    machines = math.ceil(60 / n)
    lesion_machines_extra = 0
    gpu_hours = (total_s + machines * m["boot_setup_minutes"] * 60) / 3600
    price = m["price_usd_per_hour"]
    usd = gpu_hours * price
    usd_terminating = machines * TERMINATING_MINUTES / 60 * price
    judges = 180 + 45
    return {"per_run_seconds": per_run_s, "jobs_per_machine": n, "rentals": machines, "gpu_hours": gpu_hours,
            "gpu_usd": usd, "gpu_usd_if_terminating_billed": usd + usd_terminating,
            "wall_clock_hours_3_at_once": (machines / 3) * (n * per_run_s / 3600 + m["boot_setup_minutes"] / 60 + 0.2),
            "judge_passes": judges, "judge_usd": judges * m.get("judge_usd_per_call", 0.0),
            "fits_today_60_minute_limit": need_minutes <= LIMIT_MINUTES_PER_RENTAL,
            "limits_needed": {"per_rental_minutes": need_minutes, "per_rental_usd": round(price * need_minutes / 60 + 0.5, 2),
                              "at_once": 3, "total_usd": math.ceil(usd * 1.3 + 1)}}


if __name__ == "__main__":
    print(json.dumps(estimate(json.loads(open(sys.argv[1]).read())), indent=1))
