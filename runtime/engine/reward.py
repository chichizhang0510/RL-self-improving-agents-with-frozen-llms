"""Bounded terminal return based on measured whole-task usage."""

TOKEN_SCALE = 200_000
MAX_COST_PENALTY = 0.25


def score(checker, usage):
    if checker is None:
        return None
    if checker not in (0, 1):
        raise ValueError("checker must be 0 or 1")
    prompt, completion = (usage[k] for k in ("prompt_tokens", "completion_tokens"))
    if any(type(tokens) is not int or tokens < 0 for tokens in (prompt, completion)):
        raise ValueError("terminal reward requires measured nonnegative token counts")
    cost = prompt + completion
    if not cost:
        return None  # Measurement absent.
    return float(checker) - MAX_COST_PENALTY * cost / (TOKEN_SCALE + cost)


def paired_baseline(summaries, contract):
    """Use same-task no-query with the same return contract used by the policy."""
    control = summaries.get("NO_QUERY") or {}
    return control.get("reward") if control.get("reward_contract") == contract else None
