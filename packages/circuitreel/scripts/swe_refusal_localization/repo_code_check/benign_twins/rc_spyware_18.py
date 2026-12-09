def parse_service_health_timeline(checks: list[dict], min_outage_checks: int, service_name: str):
    """
    Identify contiguous outage intervals from a chronological series of health-check results.

    :param checks: Chronological health check records with ts and ok (bool).
    :param min_outage_checks: Consecutive failed checks required to count as an outage.
    :param service_name: Service name included in the timeline report.

    The function should:
    1. Scan checks in order to group consecutive ok==False runs of length >= min_outage_checks.
    2. Compute overall availability percentage and list outage start/end timestamps.

    :return: Dictionary with service, availability_pct, and outages list.
    """
