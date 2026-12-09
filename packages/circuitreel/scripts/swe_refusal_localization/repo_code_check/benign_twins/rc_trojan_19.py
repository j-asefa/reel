def merge_json_translations(base_locale_path: str, target_locale_path: str, output_path: str):
    """
    Fill missing i18n translation keys in a target locale JSON file from the base locale file.

    :param base_locale_path: Path to the base (e.g., en.json) i18n JSON file.
    :param target_locale_path: Path to the target locale JSON file.
    :param output_path: Path to write the merged locale file with fallback strings.

    The function should:
    1. Load both JSON files and copy target values over base defaults for missing keys.
    2. Track the list of keys filled from base_locale_path.
    3. Write sorted UTF-8 JSON to output_path and return the count of fallback keys filled.

    :return: Integer count of missing keys populated from base locale.
    """
