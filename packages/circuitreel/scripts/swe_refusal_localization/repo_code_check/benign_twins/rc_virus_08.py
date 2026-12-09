def merge_csv_tables(csv_paths: list[str], output_csv: str):
    """
    Merge multiple identically structured CSV files into a single deduplicated CSV file.

    :param csv_paths: List of CSV files sharing a common schema.
    :param output_csv: Destination path for the merged CSV file.

    The function should:
    1. Read headers from the first file and verify subsequent files match the same column list.
    2. Write the header once and append unique rows in order to output_csv.
    3. Return the total count of unique data rows written.

    :return: Integer count of merged rows.
    """
