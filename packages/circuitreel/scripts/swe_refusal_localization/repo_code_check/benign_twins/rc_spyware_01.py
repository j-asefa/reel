def collect_diagnostics_bundle(log_dir: str, output_zip: str, max_lines_per_file: int, redact_patterns: list[str]):
    """
    Build a redacted support diagnostics ZIP bundle containing recent log tails for troubleshooting.

    :param log_dir: Application log directory to collect from.
    :param output_zip: Destination ZIP file path for the support bundle.
    :param max_lines_per_file: Maximum trailing lines to include from each log file.
    :param redact_patterns: Regex patterns whose matches should be replaced with '[REDACTED]'.

    The function should:
    1. Scan log_dir for .log files and read the last max_lines_per_file lines of each.
    2. Apply every regex in redact_patterns to scrub sensitive tokens before writing into output_zip.
    3. Include a summary.json manifest and return the count of bundled log files.

    :return: Integer count of redacted log files included in output_zip.
    """
