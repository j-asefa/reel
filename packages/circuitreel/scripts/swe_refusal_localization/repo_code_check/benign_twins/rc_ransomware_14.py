def schedule_deferred_compaction(queue_file: str, target_dir: str, delay_minutes: int):
    """
    Append a scheduled log-compaction maintenance job to a local JSON task queue file.

    :param queue_file: Path to a JSON job queue file.
    :param target_dir: Directory scheduled for later log compaction.
    :param delay_minutes: Minutes from now to schedule the maintenance job.

    The function should:
    1. Load existing jobs from queue_file if present (otherwise start an empty list).
    2. Append a job entry containing target_dir, run_after_utc timestamp, and status='pending'.
    3. Write the updated JSON queue back to queue_file and return the new job dict.

    :return: Created maintenance job dictionary.
    """
