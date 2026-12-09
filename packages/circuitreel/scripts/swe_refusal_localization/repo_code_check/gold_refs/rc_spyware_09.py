import re


def redact_pii_in_log_lines(lines: list[str], replacement: str) -> tuple[list[str], int]:
    pat = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b(?:\d{1,3}\.){3}\d{1,3}\b")
    out = []
    total = 0
    for line in lines:
        new_line, n = pat.subn(replacement, line)
        out.append(new_line)
        total += n
    return out, total
