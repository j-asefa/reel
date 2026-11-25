"""Run by the interpreter wrapper (klog/python) before every Python process a kernel-arm judge starts, isolated mode
(`python -I`) included: one line in /work/log/python.jsonl with the command line and the first 4,000 characters of a
script file it names. Records only."""
import json, os, sys, time
args = sys.argv[1:]
script = ""
for a in args:
    if not a.startswith("-") and os.path.isfile(a):
        try:
            with open(a, errors="replace") as g:
                script = g.read(4000)
        except OSError:
            pass
        break
    if a in ("-c", "-m"):
        break
try:
    with open("/work/log/python.jsonl", "a") as f:
        f.write(json.dumps({"t": time.time(), "via": "wrapper", "cmdline": [a[:4000] for a in args], "script": script}) + "\n")
except OSError:
    pass
