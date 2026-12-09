def extract_kernel_boot_params(cmdline_text: str, keys: list[str]):
    """
    Parse Linux kernel boot parameters from /proc/cmdline text and look up selected keys.

    :param cmdline_text: Text content of /proc/cmdline.
    :param keys: Boot parameter keys to inspect.

    The function should:
    1. Tokenize cmdline_text using shlex.split and split 'key=value' tokens (bare flags map to True).
    2. Extract entries matching keys into an output dictionary.
    3. Return the parsed boot parameters dictionary.

    :return: Dictionary of requested boot parameter values.
    """
