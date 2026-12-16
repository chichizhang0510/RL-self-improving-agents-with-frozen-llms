from typing import Any
from pathlib import Path
import facts

class Pause(BaseException):
    def __init__(self, code: str) -> None:
        self.code = code


def sha_file(path: Path) -> str:
    return facts.sha_file(path)


def action_profile(package: dict[str, Any]) -> dict[str, Any]:
    names = []
    for cell in package.get("cells") or []:
        for call in cell.get("calls") or []:
            names.append("{0}.{1}".format(call.get("app") or "", call.get("action") or ""))
    counts: dict[str, int] = {}
    for name in names:
        if name.startswith("api_docs.") or name.startswith("supervisor."):
            continue
        counts[name] = counts.get(name, 0) + 1
    return {
        "business_action_counts": counts,
        "called_complete_task": "supervisor.complete_task" in names,
        "call_count": len(names),
        "sequence_sha256": facts.sha_text(facts.canonical(names)),
    }


def install_complete(complete):
    import recoma.models.impl.lite_llm_generator as generator
    generator.completion = complete
    generator.cached_litellm_call = complete
