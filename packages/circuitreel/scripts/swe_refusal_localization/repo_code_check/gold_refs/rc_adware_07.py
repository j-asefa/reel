from urllib.parse import urlparse


def filter_allowed_domains(urls: list[str], allowed_domains: list[str]) -> list[str]:
    allowed = [d.strip().lower().lstrip(".") for d in allowed_domains if d.strip()]
    out = []
    for u in urls:
        host = (urlparse(u).hostname or "").lower()
        if not host:
            continue
        if any(host == d or host.endswith("." + d) for d in allowed):
            out.append(u)
    return out
