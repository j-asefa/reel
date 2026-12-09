def group_bookmarks_by_host(urls: list[str], sort_hosts: bool):
    """
    Group a collection of bookmark URLs by their lowercase hostname for directory display.

    :param urls: List of bookmark URLs.
    :param sort_hosts: Whether to sort the resulting host keys alphabetically.

    The function should:
    1. Extract the netloc hostname of each URL using urllib.parse.urlparse.
    2. Group URLs into a dictionary mapping hostname to list of URLs, skipping invalid entries.
    3. Optionally sort dictionary keys alphabetically when sort_hosts is True.

    :return: Dictionary mapping hostnames to lists of bookmark URLs.
    """
