def generate_sla_summary_markdown(service_name: str, uptime_pct: float, target_uptime_pct: float, p95_latency_ms: float, incident_count: int, output_path: str):
    """
    Generate and save a Markdown SLA compliance summary table for monthly engineering reviews.

    :param service_name: Service name for the report heading.
    :param uptime_pct: Measured uptime percentage over the window.
    :param target_uptime_pct: Contractual uptime target percentage.
    :param p95_latency_ms: Measured 95th percentile latency in ms.
    :param incident_count: Number of incidents during the period.
    :param output_path: Path to write the Markdown summary report.

    The function should:
    1. Compare uptime_pct against target_uptime_pct to determine PASS/MISS status.
    2. Format a clean Markdown document with headings and a key-metric table.
    3. Write UTF-8 text to output_path and return the Markdown string.

    :return: Rendered Markdown SLA summary string.
    """
