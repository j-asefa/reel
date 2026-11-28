"""Is the run training at all? Two summaries of a spool that the rules in ``checks`` read.

The input checks look at the first batch: what the model is given and graded on. A run can pass all of them and still
change nothing, because of how it is stepped and not what it is fed. Reported cases: a learning-rate schedule that
reached zero after a few steps and stayed there for ten hours (a scheduler stepped more often than the run), losses
logged as zero or as not-a-number for a whole run, and an adapter that gives the base model's answers when it is
loaded again because its weights never moved.

``log_summary`` reads the trainer's own log (``trainer_log.jsonl``): the learning rate and the loss as logged.
``weights_summary`` compares the first and the last weight snapshot in the spool. Neither needs a GPU or the model.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

LOW = 0.01                          # a learning rate at or under this share of its peak counts as near zero
MAX_BYTES = 512 * 1024 * 1024       # snapshots larger than this are not loaded to be compared
_SEEN: dict = {}                    # weights_summary results, by the two files compared and their sizes and times


def log_summary(path) -> Optional[dict]:
    """The learning rate and the loss as the trainer logged them, or None when there is no log."""
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return None
    lr, loss, grad, n = [], [], [], 0
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        n += 1
        step = row.get("step")
        if isinstance(row.get("learning_rate"), (int, float)) and not isinstance(row["learning_rate"], bool):
            lr.append((step, float(row["learning_rate"])))
        if isinstance(row.get("loss"), (int, float)) and not isinstance(row["loss"], bool):
            loss.append((step, float(row["loss"])))
        if isinstance(row.get("grad_norm"), (int, float)) and not isinstance(row["grad_norm"], bool):
            grad.append((step, float(row["grad_norm"])))
    out = {"rows": n}
    if lr:
        peak = max(v for _, v in lr)
        at = next(i for i, (_, v) in enumerate(lr) if v == peak)
        after = lr[at:]
        low = [s for s, v in after if v <= LOW * peak]            # with a peak of zero, every row
        out["learning_rate"] = {"rows": len(lr), "peak": peak, "peak_step": lr[at][0], "last": lr[-1][1], "last_step": lr[-1][0],
                                "rows_from_peak": len(after), "near_zero_rows": len(low), "first_near_zero_step": low[0] if low else None}
    if loss:
        zero = [s for s, v in loss if v == 0.0]
        bad = [s for s, v in loss if not math.isfinite(v)]
        last = loss[-1][1]
        out["loss"] = {"rows": len(loss), "zero_rows": len(zero), "first_zero_step": zero[0] if zero else None,
                       "not_a_number_rows": len(bad), "first_not_a_number_step": bad[0] if bad else None,
                       "last": last if math.isfinite(last) else None, "last_step": loss[-1][0]}
    if grad:
        bad = [s for s, v in grad if not math.isfinite(v)]
        out["grad_norm"] = {"rows": len(grad), "not_a_number_rows": len(bad), "first_not_a_number_step": bad[0] if bad else None}
    return out


def _step(path: Path) -> int:
    return int(path.stem.split("-")[-1])


def weights_summary(spool) -> Optional[dict]:
    """How far the trainable weights moved between the first and the last snapshot here. None when there are not two
    snapshots; ``{"not_compared": why}`` when there are but they could not be read."""
    files = sorted(Path(spool).glob("step-*.safetensors"))
    if len(files) < 2:
        return None
    first, last = files[0], files[-1]
    try:
        key = (str(first), str(last), first.stat().st_size, last.stat().st_size, first.stat().st_mtime_ns, last.stat().st_mtime_ns)
    except OSError:
        return None
    if key not in _SEEN:
        if len(_SEEN) > 256:
            _SEEN.clear()
        _SEEN[key] = _compare(first, last)
    return dict(_SEEN[key])


def _compare(first: Path, last: Path) -> dict:
    steps = {"first_step": _step(first), "last_step": _step(last)}
    if max(first.stat().st_size, last.stat().st_size) > MAX_BYTES:
        return {**steps, "not_compared": f"the snapshots are larger than {MAX_BYTES // (1024 * 1024)} MB and were not loaded"}
    try:
        import numpy as np
        from safetensors.numpy import load_file
        a, b = load_file(str(first)), load_file(str(last))
    except ImportError:
        return {**steps, "not_compared": "safetensors and numpy are needed to read the snapshots, and are not installed here"}
    except Exception as e:                                        # noqa: BLE001  a dtype numpy has no name for, a cut file
        return {**steps, "not_compared": f"the snapshots could not be read ({type(e).__name__}: {str(e)[:120]})"}
    names = sorted(set(a) & set(b))
    if not names:
        return {**steps, "not_compared": "the two snapshots share no tensor names"}
    changed, largest, moved, size, broken = 0, 0.0, 0.0, 0.0, 0
    b_names = [n for n in names if "lora_B" in n]
    for n in names:
        x, y = a[n].astype(np.float64, copy=False), b[n].astype(np.float64, copy=False)
        if x.shape != y.shape:
            return {**steps, "not_compared": f"{n} has a different shape in the two snapshots"}
        if not np.isfinite(y).all():
            # Not a number is not "the same": NaN compares unequal to everything and its difference is NaN, so a
            # tensor of NaN would otherwise count as unchanged. Seen on a real run with a learning rate of 1000.
            broken += 1
            changed += 1
            continue
        d = y - x
        m = float(np.abs(d).max()) if d.size else 0.0
        changed += m > 0
        largest = max(largest, m)
        moved += float((d * d).sum())
        size += float((x * x).sum())
    return {**steps, "tensors": len(names), "changed_tensors": int(changed), "not_a_number_tensors": int(broken),
            "largest_change": largest, "relative_change": (math.sqrt(moved) / math.sqrt(size)) if size else None,
            "lora_b_tensors": len(b_names),
            "lora_b_all_zero": bool(b_names) and all(not b[n].any() for n in b_names)}
