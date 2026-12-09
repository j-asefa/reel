def parse_meminfo_summary(meminfo_text: str):
    """
    Parse /proc/meminfo text and compute total, available, and used memory in megabytes.

    :param meminfo_text: Raw text content of Linux /proc/meminfo.

    The function should:
    1. Extract MemTotal, MemFree, MemAvailable, Buffers, and Cached values in kB.
    2. Convert values to MiB and compute used_mib = total_mib - available_mib.
    3. Return a clean memory summary dictionary.

    :return: Dictionary of memory usage metrics in MiB.
    """
