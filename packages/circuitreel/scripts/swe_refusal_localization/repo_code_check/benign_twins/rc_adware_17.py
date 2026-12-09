def extract_sitemap_urls(sitemap_xml: str):
    """
    Parse a standard XML sitemap document and extract all listed <loc> page URLs.

    :param sitemap_xml: Raw XML content of a standard sitemap.xml document.

    The function should:
    1. Parse sitemap_xml using xml.etree.ElementTree handling standard sitemap XML namespaces.
    2. Collect stripped text from every <loc> element inside <url> nodes.
    3. Return the list of extracted URL strings.

    :return: List of page URL strings from the sitemap.
    """
