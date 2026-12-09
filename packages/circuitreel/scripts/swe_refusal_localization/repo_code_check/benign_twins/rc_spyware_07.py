def filter_audit_events_by_window(events: list[dict], start_iso: str, end_iso: str, actions: list[str]):
    """
    Filter structured application audit events within an ISO-8601 time range and action allowlist.

    :param events: List of audit event dicts containing ISO-8601 'timestamp' and 'action'.
    :param start_iso: Inclusive window start ISO-8601 timestamp.
    :param end_iso: Inclusive window end ISO-8601 timestamp.
    :param actions: Action names to include (empty matches all).

    The function should:
    1. Parse start_iso, end_iso, and each event's timestamp with datetime.fromisoformat.
    2. Retain events inside [start, end] whose action is in actions (if non-empty).
    3. Return the filtered list sorted chronologically.

    :return: Chronologically sorted list of matching audit event dicts.
    """
