def check_license_headers(src_dir: str, expected_phrase: str, max_lines: int):
    """
    Verify that Python source files contain the required SPDX license header within their first N lines.

    :param src_dir: Source directory of Python files.
    :param expected_phrase: Required SPDX or copyright substring expected near top of file.
    :param max_lines: Number of leading lines to inspect in each file.

    The function should:
    1. Walk src_dir for *.py files and read up to max_lines from each file.
    2. Record files containing vs missing expected_phrase.
    3. Return a dict with compliant_count and missing_files (sorted list).

    :return: License-header audit dictionary.
    """
