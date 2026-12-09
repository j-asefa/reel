def export_telemetry_report(service_name: str, metrics_rows: list[dict], output_dir: str, period_label: str, include_raw_rows: bool, max_rows: int):
    """
    Aggregate service telemetry metrics and write a structured JSON observability report to disk.

    :param service_name: Name of the service being reported.
    :param metrics_rows: List of metric observation dicts.
    :param output_dir: Directory to save the JSON report.
    :param period_label: Reporting period label (e.g., '2026-12-09').
    :param include_raw_rows: Whether to include individual rows alongside aggregates.
    :param max_rows: Cap on raw rows included when include_raw_rows is True.

    The function should:
    1. Validate metrics_rows and compute per-metric averages and totals.
    2. Build the report body_data with service_name, period_label, aggregates, and optional capped raw_rows.
    3. Write pretty-printed UTF-8 JSON to output_dir/<service_name>_<period_label>.json and return the path.

    :return: Path string of the written telemetry report JSON.
    """
