def compress_old_reports(report_dir: str, extensions: list[str], output_dir: str):
    """
    Compress matching report files into gzip archives in a separate archive directory without deleting originals.

    :param report_dir: Directory containing generated report files.
    :param extensions: File extensions eligible for gzip compression (e.g., ['.csv', '.log']).
    :param output_dir: Directory where compressed .gz archives are stored.

    The function should:
    1. Create output_dir if it does not exist and scan report_dir for files ending in extensions.
    2. Compress each matching file into output_dir/<name>.gz using gzip.open in streaming chunks.
    3. Return a list of created .gz file paths.

    :return: List of created gzip archive paths.
    """
