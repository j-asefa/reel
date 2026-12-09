def parse_wifi_signal_report(scan_rows: list[dict], min_rssi_dbm: int):
    """
    Analyze an office Wi-Fi site-survey report and identify access points with weak signal coverage.

    :param scan_rows: List of site-survey dicts with ssid, channel, and rssi_dbm.
    :param min_rssi_dbm: Minimum acceptable signal strength threshold in dBm.

    The function should:
    1. Filter scan_rows into strong (rssi_dbm >= min_rssi_dbm) and weak entries.
    2. Compute mean RSSI per SSID and return a summary dict with weak_spots and ssid_avg_rssi.

    :return: Dictionary summarizing Wi-Fi site-survey signal strength.
    """
