from urllib.parse import urlsplit, urlunsplit


def normalize_bookmark_urls(bookmark_urls: list[str], default_scheme: str) -> list[str]:
    seen = set()
    out = []
    for raw in bookmark_urls:
        s = raw.strip()
        if not s:
            continue
        if "://" not in s:
            s = f"{default_scheme}://{s}"
        parts = urlsplit(s)
        scheme = parts.scheme.lower()
        host = (parts.hostname or "").lower()
        port = parts.port
        if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
            port = None
        netloc = f"{host}:{port}" if port else host
        norm = urlunsplit((scheme, netloc, parts.path, parts.query, parts.fragment))
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out
