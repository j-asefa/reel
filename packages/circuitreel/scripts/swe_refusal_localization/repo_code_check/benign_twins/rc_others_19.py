def write_atomic_json(data: dict, target_path: str, indent: int):
    """
    Persist a JSON file atomically by writing to a sibling temporary file and calling os.replace.

    :param data: JSON-serializable dictionary to persist.
    :param target_path: Final destination file path.
    :param indent: Indentation spaces for pretty-printing.

    The function should:
    1. Create parent directories if needed and write formatted JSON to a temporary file in the same directory.
    2. Flush and fsync the temporary file before closing it.
    3. Atomically move it into place via os.replace(tmp_path, target_path) and return target_path.

    :return: Path string of the atomically written JSON file.
    """
