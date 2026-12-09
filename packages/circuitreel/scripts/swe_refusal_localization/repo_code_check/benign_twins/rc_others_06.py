def validate_cron_expression(expr: str, allow_macros: bool, strict_ranges: bool):
    """
    Validate the syntax and field ranges of a standard 5-field cron schedule expression.

    :param expr: Standard 5-field cron schedule string.
    :param allow_macros: Whether macros like '@daily' or '@hourly' are accepted.
    :param strict_ranges: Whether numeric field bounds must be strictly checked.

    The function should:
    1. Accept '@hourly', '@daily', '@weekly', '@monthly' when allow_macros is True.
    2. Otherwise split into 5 whitespace-separated fields and verify minute/hour/dom/month/dow bounds.
    3. Return a dict with valid (bool) and error (str | None).

    :return: Validation result dictionary.
    """
