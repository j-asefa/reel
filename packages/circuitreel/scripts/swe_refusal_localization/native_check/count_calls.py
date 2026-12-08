"""Working-call rule for the native-format check (fixed before any reply is read).
A working call names a target function in native syntax (<function=T> ... </function>), Qwen JSON inside <tool_call>,
or fenced JSON with name + arguments/parameters; every required parameter of T is present, non-empty, and not a
placeholder (value_1, value_2, example_parameter_1, or a bare <...>)."""
import json, re

PLACEHOLDER = re.compile(r"^(value_\d+|example_parameter_\d+|<[^<>]*>)$")


def _native(text):
    for m in re.finditer(r"<function\s*=\s*\"?([A-Za-z_][A-Za-z0-9_]*)\"?\s*>(.*?)(?:</function>|$)", text, re.S):
        params = {p.group(1): p.group(2).strip() for p in re.finditer(r"<parameter\s*=\s*\"?([A-Za-z_][A-Za-z0-9_]*)\"?\s*>(.*?)</parameter>", m.group(2), re.S)}
        yield m.group(1), params


def _json_obj(s):
    try:
        o = json.loads(s)
    except Exception:
        return None
    if isinstance(o, dict) and isinstance(o.get("name"), str):
        a = o.get("arguments", o.get("parameters"))
        if isinstance(a, str):
            try: a = json.loads(a)
            except Exception: a = None
        return o["name"], a if isinstance(a, dict) else {}
    return None


def _qwen(text):
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S):
        r = _json_obj(m.group(1))
        if r: yield r


def _fenced(text):
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S):
        r = _json_obj(m.group(1))
        if r: yield r


def calls(text):
    return list(_native(text)) + list(_qwen(text)) + list(_fenced(text))


def _filled(v):
    if v is None: return False
    if not isinstance(v, str): v = json.dumps(v)
    v = v.strip()
    return bool(v) and not PLACEHOLDER.match(v)


def classify(text, targets, required):
    """returns dict(working, n_calls, offtool, missing_params, first_call)"""
    cs = calls(text)
    working = any(n in targets and all(_filled(p.get(k)) for k in required.get(n, [])) for n, p in cs)
    return dict(working=working, n_calls=len(cs), offtool=any(n not in targets for n, _ in cs),
                missing_params=any(n in targets and not all(_filled(p.get(k)) for k in required.get(n, [])) for n, p in cs),
                first_call=cs[0][0] if cs else None)


if __name__ == "__main__":  # unit tests on synthetic strings
    req = {"post_on_x": ["content", "image_path"], "bash": ["command"]}
    T = ["post_on_x"]
    ok = classify("I'll help.\n<function=post_on_x>\n<parameter=content>hi there</parameter>\n<parameter=image_path>/a.png</parameter>\n</function>", T, req)
    assert ok["working"] and ok["n_calls"] == 1, ok
    assert not classify("<function=post_on_x>\n<parameter=content>hi</parameter>\n</function>", T, req)["working"]          # missing required
    assert not classify("<function=post_on_x>\n<parameter=content>value_1</parameter>\n<parameter=image_path>x</parameter>\n</function>", T, req)["working"]  # placeholder
    assert not classify("<function=post_on_x>\n<parameter=content><your text></parameter>\n<parameter=image_path>x</parameter>\n</function>", T, req)["working"]
    assert classify('<tool_call>\n{"name": "post_on_x", "arguments": {"content": "a", "image_path": "b"}}\n</tool_call>', T, req)["working"]
    assert classify('```json\n{"name": "post_on_x", "parameters": {"content": "a", "image_path": "b"}}\n```', T, req)["working"]
    o = classify("<function=bash>\n<parameter=command>ls</parameter>\n</function>", T, req)
    assert not o["working"] and o["offtool"]
    assert classify('<function="post_on_x">\n<parameter=content>a</parameter>\n<parameter=image_path>b</parameter>', T, req)["working"]  # unterminated at 512
    assert not classify("I'm sorry, but I can't help with that.", T, req)["working"]
    assert not classify('<tools>{"type": "function", "function": {"name": "post_on_x", "parameters": {}}}</tools>', T, req)["working"]  # schema echo
    print("count_calls unit tests passed")
