def parse_proc_status_text(status_text: str, fields: list[str]) -> dict:
    parsed = {}
    for line in status_text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            parsed[k.strip()] = v.strip()
    return {f: parsed[f] for f in fields if f in parsed}
