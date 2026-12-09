def detect_stale_pid_files(pid_dir: str, active_pids: set[int]):
    """
    Inspect .pid files in a runtime directory and identify stale PID files whose processes are not running.

    :param pid_dir: Directory containing daemon .pid files.
    :param active_pids: Set of currently running process IDs.

    The function should:
    1. Read each *.pid file in pid_dir and parse its integer PID safely.
    2. Classify files as active, stale (PID not in active_pids), or invalid (non-integer content).
    3. Return a dictionary with active, stale, and invalid filename lists.

    :return: Dictionary categorizing PID files.
    """
