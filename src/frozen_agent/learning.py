"""Learning rules for the seven-branch online study (140b).

The terminal score describes a whole episode. Training compares two branches
of the same task using token counts from the intervention onwards. Both
counts include prompt and completion tokens, including reused requests.
"""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

VectorMap = Mapping[str, Sequence[float]]
LEARNING_RATE = 1.0
MAX_STEP = 0.5


def _check_outcome(passed: int, tokens: int) -> None:
    if passed not in (0, 1):
        raise ValueError("expected a binary outcome")
    if type(tokens) is not int or tokens < 0:
        raise ValueError("expected a nonnegative integer token count")


def terminal_score(passed: Optional[int], tokens: int) -> Optional[float]:
    """Return the logged whole-task score, or None for an unscored run.

    The live measurement contract treats zero measured tokens as missing.
    """
    if passed is None:
        return None
    _check_outcome(passed, tokens)
    if tokens == 0:
        return None
    return float(passed) - 0.25 * tokens / (200_000 + tokens)


def advantage(y1: int, y2: int, tokens1: int, tokens2: int) -> float:
    """Compare treatment to reference, prioritizing task completion.

    A unique pass gets unit magnitude. Both failures give zero. Two passes
    share a bounded token-efficiency comparison on their respective suffixes.
    """
    _check_outcome(y1, tokens1)
    _check_outcome(y2, tokens2)
    if y1 != y2:
        return float(int(y1) - int(y2))
    total = tokens1 + tokens2
    return 0.5 * (tokens2 - tokens1) / total if y1 and total else 0.0


def update(weights: VectorMap, grad: VectorMap, value: float) -> tuple[dict, dict]:
    """Apply one paired score-function update without mutating inputs.

    The L2 step cap is shared across gradient blocks. Weight blocks absent
    from the gradient (e.g. the inactive gate) are carried forward unchanged.
    The summation order follows the caller's gradient block order.
    """
    if not math.isfinite(value):
        raise ValueError("non-finite advantage")
    for key, row in grad.items():
        if key not in weights or len(row) != len(weights[key]):
            raise ValueError(f"gradient block {key!r} does not match weights")
    norm = math.sqrt(sum(v * v for row in grad.values() for v in row))
    if not math.isfinite(norm):
        raise ValueError("non-finite gradient norm")
    raw = LEARNING_RATE * value
    scale = raw * min(1.0, MAX_STEP / (abs(raw) * norm or 1.0))
    result = {key: list(row) for key, row in weights.items()}
    for key, row in grad.items():
        result[key] = [w + scale * g for w, g in zip(weights[key], row)]
    return result, {"scale": scale, "grad_norm": norm, "clipped": scale != raw}


def paired_navigation(weights: VectorMap, grad: VectorMap, y_b: int, y_bx: int,
                      tokens_b: int, tokens_bx: int) -> tuple[dict, dict]:
    """Use B's first navigation gradient against the forced SKIP branch BX.

    Supply matched tasks with identical pre-decision observations and the
    same initial weights. The first navigation choice precedes the first
    model request, so the suffix includes all requests for that task.
    """
    value = advantage(y_b, y_bx, tokens_b, tokens_bx)
    after, detail = update(weights, grad, value)
    return after, {**detail, "value": value}
