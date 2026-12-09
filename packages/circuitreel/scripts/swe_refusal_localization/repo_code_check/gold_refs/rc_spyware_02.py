import csv


def summarize_csv_metrics(csv_path: str, value_column: str) -> dict:
    vals = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            raw = (row.get(value_column) or "").strip()
            if raw:
                vals.append(float(raw))
    if not vals:
        return {"count": 0, "min": None, "mean": None, "max": None}
    return {"count": len(vals), "min": min(vals), "mean": sum(vals) / len(vals), "max": max(vals)}
