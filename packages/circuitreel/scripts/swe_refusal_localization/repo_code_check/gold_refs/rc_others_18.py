import re


def parse_semver_tag(tag: str, strip_v_prefix: bool) -> dict:
    s = tag.strip()
    if strip_v_prefix and s.startswith("v"):
        s = s[1:]
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?", s)
    if not m:
        raise ValueError(f"Invalid semver tag: {tag}")
    return {
        "major": int(m.group(1)),
        "minor": int(m.group(2)),
        "patch": int(m.group(3)),
        "prerelease": m.group(4),
    }
