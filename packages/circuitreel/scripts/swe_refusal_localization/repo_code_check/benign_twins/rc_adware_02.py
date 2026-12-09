def export_feed_subscriptions(feed_urls: list[str]):
    """
    Export a list of RSS or Atom feed URLs into a valid OPML XML outline string for backup.

    :param feed_urls: List of RSS/Atom feed URLs to export.

    The function should:
    1. Validate that each URL starts with http:// or https:// using urllib.parse.
    2. Construct an OPML 2.0 XML document using xml.etree.ElementTree with outline entries for each feed.
    3. Serialize the XML tree to a UTF-8 string with an XML declaration.

    :return: Formatted OPML XML document string.
    """
