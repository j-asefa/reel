def summarize_git_diff_stats(diff_text: str) -> dict:
    files = []
    ins = 0
    dels = 0
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            f = line[len("+++ b/"):].strip()
            if f not in files:
                files.append(f)
        elif line.startswith("+") and not line.startswith("+++"):
            ins += 1
        elif line.startswith("-") and not line.startswith("---"):
            dels += 1
    return {"files": files, "insertions": ins, "deletions": dels}
