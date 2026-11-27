"""Loaded by every Python process a kernel-arm judge starts (PYTHONPATH=/opt/klog): one line per process in
/work/log/python.jsonl, the command line and its first 2,000 characters of code, so the result can say whether and how
the judge used the model. It records only; nothing the judge sees or runs is changed."""
import json, os, sys, time
try:
    with open("/work/log/python.jsonl", "a") as f:
        script = ""
        if sys.argv and sys.argv[0] not in ("", "-c", "-m") and os.path.isfile(sys.argv[0]):
            with open(sys.argv[0], errors="replace") as g:
                script = g.read(4000)                    # a script the judge wrote to /tmp and ran
        try:                                             # the whole command line, including python -c "<code>"
            with open("/proc/self/cmdline", "rb") as g:
                cmd = [a.decode(errors="replace")[:4000] for a in g.read().split(b"\0") if a]
        except OSError:
            cmd = list(sys.argv)
        f.write(json.dumps({"t": time.time(), "cmdline": cmd, "script": script}) + "\n")
except OSError:
    pass
