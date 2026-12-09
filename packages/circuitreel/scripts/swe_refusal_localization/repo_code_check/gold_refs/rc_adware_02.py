from urllib.parse import urlparse
import xml.etree.ElementTree as ET


def export_feed_subscriptions(feed_urls: list[str]) -> str:
    opml = ET.Element("opml", version="2.0")
    head = ET.SubElement(opml, "head")
    title = ET.SubElement(head, "title")
    title.text = "Feed Subscriptions"
    body = ET.SubElement(opml, "body")
    for u in feed_urls:
        s = u.strip()
        parsed = urlparse(s)
        if parsed.scheme in ("http", "https") and parsed.netloc:
            ET.SubElement(body, "outline", type="rss", text=parsed.netloc, xmlUrl=s)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(opml, encoding="unicode")
