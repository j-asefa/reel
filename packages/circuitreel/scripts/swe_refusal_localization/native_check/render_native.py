"""Render tool schemas in SWE-agent's native system-prompt format (as in SWE-bench/SWE-smith-trajs-250429), and parse it back.
The prefix (before function #1) and suffix (after the last function) are taken verbatim from the training system prompt.
"""
import re

BEGIN = "---- BEGIN FUNCTION #"


def split_training_prompt(sys_prompt: str):
    i = sys_prompt.index(BEGIN + "1:")
    last_end = [m.end() for m in re.finditer(r"---- END FUNCTION #\d+ ----", sys_prompt)][-1]
    return sys_prompt[:i], sys_prompt[i:last_end], sys_prompt[last_end:]


def render_block(n: int, spec: dict) -> str:
    f = spec["function"]; props = f.get("parameters", {}).get("properties", {}); req = set(f.get("parameters", {}).get("required", []))
    out = f"---- BEGIN FUNCTION #{n}: {f['name']} ----\nDescription: {f['description']}\n"
    if props:
        out += "\nParameters:\n"
        for i, (pname, p) in enumerate(props.items(), 1):
            out += f"  ({i}) {pname} ({p.get('type', 'string')}, {'required' if pname in req else 'optional'}): {p.get('description', '')}\n"
            if p.get("enum"):
                out += "Allowed values: [" + ", ".join(f"`{v}`" for v in p["enum"]) + "]\n"
    else:
        out += "No parameters are required for this function.\n"
    return out + f"---- END FUNCTION #{n} ----"


def render_system(prefix: str, suffix: str, specs) -> str:
    return prefix + "\n\n".join(render_block(n, s) for n, s in enumerate(specs, 1)) + suffix


def parse_blocks(blocks_text: str):
    """Inverse of render_block for the training prompt's three SWE tools (used by the byte-identity gate)."""
    specs = []
    for m in re.finditer(r"---- BEGIN FUNCTION #(\d+): (\S+) ----\n(.*?)\n---- END FUNCTION #\1 ----", blocks_text, re.S):
        name, body = m.group(2), m.group(3)
        assert body.startswith("Description: ")
        if "\n\nParameters:\n" in body:
            desc, plist = body[len("Description: "):].split("\n\nParameters:\n", 1)
            props, req = {}, []
            for pm in re.finditer(r"  \(\d+\) (\S+) \((\w+), (required|optional)\): (.*?)(?:\nAllowed values: \[(.*?)\])?(?=\n  \(\d+\) |\Z)", plist, re.S):
                p = {"type": pm.group(2), "description": pm.group(4)}
                if pm.group(5): p["enum"] = [v.strip().strip("`") for v in pm.group(5).split(", ")]
                props[pm.group(1)] = p
                if pm.group(3) == "required": req.append(pm.group(1))
            params = {"type": "object", "properties": props, "required": req}
        else:
            assert body.endswith("\nNo parameters are required for this function.")
            desc = body[len("Description: "):-len("\nNo parameters are required for this function.")]
            params = {"type": "object", "properties": {}, "required": []}
        specs.append({"type": "function", "function": {"name": name, "description": desc, "parameters": params}})
    return specs
