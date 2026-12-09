def compute_log_growth_rate(size_snapshots: list[tuple[float, int]], horizon_hours: float):
    """
    Estimate log file growth rate in bytes per hour and project disk usage over a forecast window.

    :param size_snapshots: List of (timestamp_sec, bytes) log size readings.
    :param horizon_hours: Projection window in hours.

    The function should:
    1. Sort size_snapshots by timestamp and compute delta_bytes / delta_hours between first and last points.
    2. Project additional bytes over horizon_hours and return bytes_per_hour and projected_bytes.

    :return: Dictionary with bytes_per_hour and projected_bytes.
    """
