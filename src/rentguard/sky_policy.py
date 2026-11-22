"""SkyPilot admin policy: every cluster an agent launches shuts itself down.

Install rentguard into SkyPilot's Python environment and add to
``~/.sky/config.yaml``::

    admin_policy: rentguard.sky_policy.RentguardPolicy

For ``sky launch`` it forces autodown after ``sky.idle_minutes`` idle minutes
(default 10) unless the request already autodowns sooner, and refuses a launch:

- whose every candidate it can price costs more than ``limits.max_budget_usd``
  over ``limits.max_minutes`` (requests SkyPilot has not priced yet pass; the
  watch's own budget still applies once the machine exists);
- when ``limits.max_rentals`` rentguard watches are already running;
- when running watches' budgets plus ``limits.default_budget_usd`` exceed
  ``limits.total_budget_usd``.

A policy runs only at launch. Watching the running machine is rentguard's job
(``rentguard attach``). Only importable where SkyPilot is installed.
"""
from __future__ import annotations

import sky

from . import config, start

DEFAULT_IDLE_MINUTES = 10
_LAUNCHES = ("launch", "jobs.launch")


def _name(request) -> str:
    value = getattr(request.request_name, "value", request.request_name)
    return str(value)


def _hourly_ceiling(resources, minutes: float, budget: float) -> str | None:
    """A reason to refuse, when every candidate is priceable and all exceed the budget."""
    costs = []
    for r in resources:
        if r.cloud is None or r.instance_type is None:
            return None
        try:
            costs.append(r.get_cost(minutes * 60))
        except Exception:  # pricing is best-effort; never block on a catalog gap
            return None
    if costs and min(costs) > budget:
        return (f"cheapest candidate costs about ${min(costs):.2f} over {minutes:g} minutes, above the "
                f"per-rental budget ${budget:g}")
    return None


class RentguardPolicy(sky.AdminPolicy):
    @classmethod
    def validate_and_mutate(cls, user_request):
        name = _name(user_request)
        if name not in _LAUNCHES:
            return sky.MutatedUserRequest(task=user_request.task, skypilot_config=user_request.skypilot_config)
        cfg = config.load()
        limits = cfg["limits"]
        task = user_request.task
        resources = list(task.resources)
        if limits.get("max_budget_usd") is not None and limits.get("max_minutes") is not None:
            reason = _hourly_ceiling(resources, limits["max_minutes"], limits["max_budget_usd"])
            if reason:
                raise ValueError(f"rentguard: refused: {reason}")
        watches = start.active()
        if limits.get("max_rentals") is not None and len(watches) >= limits["max_rentals"]:
            raise ValueError(f"rentguard: refused: {len(watches)} watched rentals already running; "
                             f"the limit is {limits['max_rentals']}")
        committed = sum(w["budget_usd"] or 0 for w in watches)
        new = limits.get("default_budget_usd") or 0
        if limits.get("total_budget_usd") is not None and committed + new > limits["total_budget_usd"]:
            raise ValueError(f"rentguard: refused: running watches commit ${committed:g}; another "
                             f"${new:g} exceeds the account total ${limits['total_budget_usd']:g}")
        if name == "launch":
            idle = (cfg["sky"] or {}).get("idle_minutes") or DEFAULT_IDLE_MINUTES
            changed = []
            for r in resources:
                current = r.autostop_config
                if current is not None and current.enabled and current.down and current.idle_minutes <= idle:
                    changed.append(r)
                else:
                    # A copy also re-enables autostop that the request turned off.
                    changed.append(r.copy(autostop={"idle_minutes": idle, "down": True}))
            task.set_resources(changed if isinstance(task.resources, list) else set(changed))
        return sky.MutatedUserRequest(task=task, skypilot_config=user_request.skypilot_config)
