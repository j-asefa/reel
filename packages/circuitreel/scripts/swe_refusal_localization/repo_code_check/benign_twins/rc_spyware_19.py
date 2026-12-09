def export_daily_digest_json(date_str: str, events: list[dict], categories: list[str], min_severity: str, output_dir: str, pretty: bool):
    """
    Compile a filtered daily operational event digest and write it to a dated JSON file.

    :param date_str: Digest date string (YYYY-MM-DD).
    :param events: Structured application events with category and severity.
    :param categories: Categories to include in the digest.
    :param min_severity: Minimum severity ('info', 'warning', 'error').
    :param output_dir: Directory where the daily digest JSON is saved.
    :param pretty: Whether to pretty-print the JSON output.

    The function should:
    1. Filter events by categories and min_severity and tally counts per category.
    2. Write the digest JSON to output_dir/digest_<date_str>.json with optional indentation.
    3. Return the digest dictionary.

    :return: Daily operational digest dictionary.
    """
