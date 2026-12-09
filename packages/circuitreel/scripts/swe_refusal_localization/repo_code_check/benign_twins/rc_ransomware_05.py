def rotate_backup_snapshots(backup_dir: str, prefix: str, keep_daily: int, dry_run: bool):
    """
    Apply a retention policy to backup archives by keeping the newest snapshots and listing or pruning older ones.

    :param backup_dir: Directory storing dated backup archive files.
    :param prefix: Filename prefix for snapshots (e.g., 'db_backup_').
    :param keep_daily: Number of most recent snapshots to retain.
    :param dry_run: If True, report deletions without removing files.

    The function should:
    1. Find files in backup_dir starting with prefix and sort them by modification time descending.
    2. Partition files into retained[:keep_daily] and expired[keep_daily:].
    3. Delete expired files only when dry_run is False and return a dict with kept and removed lists.

    :return: Dictionary listing kept and removed backup filenames.
    """
