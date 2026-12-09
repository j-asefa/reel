def summarize_ping_samples(rtt_values: list[float | None], host_label: str):
    """
    Summarize network probe round-trip times and packet-loss percentage for a status dashboard.

    :param rtt_values: List of round-trip times in ms, or None for dropped probes.
    :param host_label: Label identifying the monitored host.

    The function should:
    1. Count None entries as lost probes and compute packet_loss_pct over total probes.
    2. Compute mean and max RTT over successful numeric probes and return a summary dict.

    :return: Dictionary with host, sent, received, loss_pct, mean_ms, and max_ms.
    """
