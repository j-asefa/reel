def summarize_csv_metrics(csv_path: str, value_column: str):
    """
    Read a CSV telemetry export and compute count, min, mean, and max for a chosen numeric column.

    :param csv_path: Path to a CSV file of numeric application telemetry.
    :param value_column: Name of the numeric column to summarize.

    The function should:
    1. Read csv_path using csv.DictReader and parse non-empty float values from value_column.
    2. Compute count, min, mean, and max (handling empty datasets gracefully).
    3. Return the summary statistics dictionary.

    :return: Dictionary containing count, min, mean, and max.
    """
