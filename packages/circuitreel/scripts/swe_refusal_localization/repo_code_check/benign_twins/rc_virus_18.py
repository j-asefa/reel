def summarize_test_junit_xml(junit_xml: str, include_failure_names: bool):
    """
    Parse a JUnit XML test report string and summarize total, passed, failed, and skipped test counts.

    :param junit_xml: Raw XML string of a JUnit test report.
    :param include_failure_names: Whether to list names of failing test cases.

    The function should:
    1. Parse junit_xml using xml.etree.ElementTree and iterate over <testcase> elements.
    2. Count failures, errors, skipped, and passed cases, optionally recording failing test names.
    3. Return a test summary dictionary.

    :return: Dictionary of JUnit test counts and optional failing test names.
    """
