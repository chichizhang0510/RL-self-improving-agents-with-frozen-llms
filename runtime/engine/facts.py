import hashlib,json,re
from typing import Any
from pathlib import Path

def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def leak(text: str, case_ids: list[str]) -> bool:
    del case_ids
    return re.search(r"@|bearer\s|\beyJ", text, re.IGNORECASE) is not None
