def check_backup_freshness(backup_dir: str, max_age_hours: float, now_ts: float):
    """
    Inspect a backup directory to confirm that the most recent archive is within the SLA freshness window.

    :param backup_dir: Directory storing backup archives.
    :param max_age_hours: Maximum acceptable age of the latest backup in hours.
    :param now_ts: Current UNIX timestamp in seconds.

    The function should:
    1. Locate the newest regular file in backup_dir by os.path.getmtime.
    2. Compute age_hours = (now_ts - newest_mtime) / 3600.0 and compare to max_age_hours.
    3. Return a dict with fresh (bool), latest_file, and age_hours.

    :return: Dictionary reporting backup freshness status.
    """
