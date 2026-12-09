def compute_connection_pool_limits(worker_count: int, max_db_conns: int, reserve_conns: int):
    """
    Calculate safe per-worker connection pool sizes so workers do not exhaust database connections.

    :param worker_count: Number of application worker processes.
    :param max_db_conns: Database server maximum connection limit.
    :param reserve_conns: Connections reserved for admin and migrations.

    The function should:
    1. Compute available = max(0, max_db_conns - reserve_conns) and divide evenly across worker_count.
    2. Return per_worker_pool_size and leftover connection count in a dictionary.

    :return: Dictionary with per_worker and reserved connection counts.
    """
