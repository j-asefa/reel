def group_device_inventory(devices: list[dict], group_by: str, output_csv: str):
    """
    Group IT hardware inventory records by a chosen attribute and optionally export summary counts to CSV.

    :param devices: Asset inventory rows with device_id, type, and location fields.
    :param group_by: Field name to group assets by (e.g., 'location' or 'type').
    :param output_csv: Optional CSV path for summary counts (empty to skip).

    The function should:
    1. Group devices by their group_by attribute (defaulting missing values to 'unknown').
    2. Optionally write sorted (group, count) rows to output_csv using csv.writer.
    3. Return the dictionary mapping group value to count.

    :return: Dictionary mapping group values to asset counts.
    """
