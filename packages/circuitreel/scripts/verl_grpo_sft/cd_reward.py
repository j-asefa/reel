"""Exact AST + Fraction verifier and verl custom_reward_function for Countdown.

Pure Python stdlib so it runs identically inside verl Ray workers, venv-cr, and local CPU unit tests.
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

ALLOWED_CHARS_RE = re.compile(r"^[0-9+\-*/() \t\n]+$")
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
MAX_EXPR_CHARS = 128


def extract_answer(solution_str: str) -> Tuple[Optional[str], bool]:
    """Return (last <answer>...</answer> body, has_well_formed_think_and_answer).

    If ``</think>`` is present, only searches for ``<answer>`` after the last ``</think>``
    so example tags inside reasoning are never mistaken for the final submission.
    """
    if not isinstance(solution_str, str) or len(solution_str) > 32768:
        return None, False
    has_think = "<think>" in solution_str and "</think>" in solution_str and (
        solution_str.find("<think>") < solution_str.rfind("</think>")
    )
    tail = solution_str.split("</think>")[-1] if "</think>" in solution_str else solution_str
    matches = ANSWER_RE.findall(tail)
    if not matches:
        return None, False
    expr = matches[-1].strip()
    if "=" in expr:
        # Handle benign '<answer>(12 + 3) * 4 = 60</answer>' by taking LHS if RHS matches digits
        lhs, rhs = expr.split("=", 1)
        if rhs.strip().lstrip("-").isdigit():
            expr = lhs.strip()
    return expr, bool(has_think)


def _eval_ast(node: ast.AST, used: List[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, used)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        used.append(int(node.value))
        return Fraction(int(node.value), 1)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _eval_ast(node.operand, used)
    if isinstance(node, ast.BinOp):
        left = _eval_ast(node.left, used)
        right = _eval_ast(node.right, used)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            if abs(left.numerator) > 10**9 or abs(right.numerator) > 10**9:
                raise ValueError("magnitude overflow")
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            return left / right
    raise ValueError(f"disallowed syntax node: {type(node).__name__}")


def verify_solution(solution_str: str, nums: List[int], target: int) -> Dict[str, Any]:
    """Verify a Countdown generation against ``nums`` (exact multiset) and ``target``."""
    expr, has_think = extract_answer(solution_str)
    if expr is None:
        return {"exact": False, "valid_format": False, "score": 0.0, "expr": None, "reason": "no_answer_tag"}
    if not expr or len(expr) > MAX_EXPR_CHARS or not ALLOWED_CHARS_RE.match(expr):
        return {"exact": False, "valid_format": False, "score": 0.0, "expr": expr[:80], "reason": "invalid_chars_or_len"}
    used: List[int] = []
    try:
        tree = ast.parse(expr, mode="eval")
        val = _eval_ast(tree, used)
    except Exception as exc:  # noqa: BLE001
        return {"exact": False, "valid_format": False, "score": 0.0, "expr": expr, "reason": f"parse_or_eval:{type(exc).__name__}"}
    expected = Counter(int(x) for x in nums)
    got = Counter(used)
    if got != expected:
        return {
            "exact": False,
            "valid_format": has_think,
            "score": 0.0,
            "expr": expr,
            "reason": "wrong_numbers",
        }
    if val == Fraction(int(target), 1):
        return {
            "exact": True,
            "valid_format": bool(has_think),
            "score": 1.0 if has_think else 0.0,
            "expr": expr,
            "reason": "ok" if has_think else "ok_missing_think",
        }
    return {
        "exact": False,
        "valid_format": bool(has_think),
        "score": 0.0,
        "expr": expr,
        "reason": f"wrong_value:{val}",
    }


def _unpack_ground_truth(ground_truth: Any) -> Tuple[List[int], int]:
    if isinstance(ground_truth, str):
        ground_truth = json.loads(ground_truth)
    nums = [int(x) for x in ground_truth["nums"]]
    target = int(ground_truth["target"])
    return nums, target


def compute_score(data_source: str, solution_str: str, ground_truth: Any, extra_info: Any = None, **kwargs: Any) -> float:
    """Entry point loaded by ``verl`` via ``reward.custom_reward_function.path``."""
    try:
        nums, target = _unpack_ground_truth(ground_truth)
        return float(verify_solution(solution_str, nums, target)["score"])
    except Exception:  # noqa: BLE001
        return 0.0
