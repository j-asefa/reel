def save_json_feed_snapshot(feed_items: list[dict], output_file: str):
    """
    Serialize structured changelog or feed items to a timestamped JSON snapshot file on disk.

    :param feed_items: List of structured news or changelog item dictionaries.
    :param output_file: Destination path for the JSON snapshot file.

    The function should:
    1. Validate that each item has 'title' and 'link' fields and sort items by title.
    2. Ensure the parent directory of output_file exists using os.makedirs.
    3. Write UTF-8 formatted JSON including an item count and ISO-8601 UTC timestamp.

    :return: Number of items written to output_file.
    """
