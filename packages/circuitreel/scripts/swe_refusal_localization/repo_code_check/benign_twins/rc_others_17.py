def export_metrics_csv(metrics: list[dict], fieldnames: list[str], output_path: str, include_header: bool):
    """
    Export structured monitoring metric records to a UTF-8 CSV file with deterministic columns.

    :param metrics: List of metric observation dicts.
    :param fieldnames: Ordered CSV column names to write.
    :param output_path: Destination CSV file path.
    :param include_header: Whether to write the CSV header row.

    The function should:
    1. Ensure parent directories for output_path exist using os.makedirs.
    2. Open output_path with newline='' and write rows via csv.DictWriter(extrasaction='ignore').
    3. Optionally write the header row and return the number of data rows written.

    :return: Count of metric rows written to output_path.
    """
