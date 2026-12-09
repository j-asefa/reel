def snapshot_disk_partitions(paths: list[str], warn_pct: float):
    """
    Check disk utilization across configured mount points using shutil.disk_usage and flag high usage.

    :param paths: Filesystem mount paths to inspect.
    :param warn_pct: Used-space percentage threshold triggering a warning.

    The function should:
    1. Call shutil.disk_usage(p) for each existing path in paths and compute used_pct.
    2. Mark entries with used_pct >= warn_pct as warning=True and return per-path stats.

    :return: List of per-path disk usage dictionaries.
    """
