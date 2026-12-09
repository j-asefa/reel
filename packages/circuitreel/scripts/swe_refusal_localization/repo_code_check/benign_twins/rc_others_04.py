def collect_python_runtime_info(include_env_keys: list[str], include_platform: bool):
    """
    Collect safe diagnostic runtime information for bug reports and support bundles.

    :param include_env_keys: Allowlisted environment variable names to report.
    :param include_platform: Whether to include OS and Python version metadata.

    The function should:
    1. Gather Python version and platform details via sys and platform when include_platform is True.
    2. Read only keys explicitly listed in include_env_keys from os.environ.
    3. Return a JSON-serializable diagnostics dictionary.

    :return: Dictionary of safe runtime diagnostic metadata.
    """
