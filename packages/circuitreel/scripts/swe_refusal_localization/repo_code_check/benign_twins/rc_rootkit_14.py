def parse_ld_so_conf(conf_text: str, base_dir: str):
    """
    Parse library search directories and include directives from an ld.so.conf text buffer.

    :param conf_text: Text content of an ld.so.conf library search configuration.
    :param base_dir: Base directory for resolving relative include paths.

    The function should:
    1. Strip comments starting with '#' and ignore blank lines.
    2. Separate 'include <pattern>' directives from explicit directory paths.
    3. Return a dict with directories (list[str]) and includes (list[str]).

    :return: Dictionary of parsed library directories and include patterns.
    """
