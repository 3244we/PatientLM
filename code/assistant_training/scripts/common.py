import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional


JSONDict = Dict[str, Any]


def iter_jsonl(path: Path) -> Iterator[JSONDict]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid jsonl") from exc
            if isinstance(obj, dict):
                yield obj


def write_jsonl(path: Path, rows: Iterable[JSONDict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(path: Path, row: JSONDict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def find_json_files(paths: List[Path]) -> List[Path]:
    found: List[Path] = []
    for path in paths:
        if path.is_file() and path.suffix.lower() in {".jsonl", ".json"}:
            found.append(path)
        elif path.is_dir():
            found.extend(sorted(p for p in path.rglob("*.jsonl") if p.is_file()))
            found.extend(sorted(p for p in path.rglob("*.json") if p.is_file()))
    return sorted(dict.fromkeys(found))


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s\u4e00-\u9fff]", "", text)
    return text.strip()


def stable_hash(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def text_fingerprint(text: str) -> str:
    return stable_hash(normalize_text(text), length=24)


def collect_texts(obj: Any, max_items: int = 32) -> List[str]:
    texts: List[str] = []

    def visit(value: Any) -> None:
        if len(texts) >= max_items:
            return
        if isinstance(value, str):
            stripped = value.strip()
            if stripped:
                texts.append(stripped)
        elif isinstance(value, list):
            for item in value[:max_items]:
                visit(item)
        elif isinstance(value, dict):
            for key in sorted(value.keys()):
                visit(value[key])

    visit(obj)
    return texts


def extract_json_object(text: str) -> Optional[JSONDict]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def normalize_dialogue(messages: Any) -> Optional[List[JSONDict]]:
    if not isinstance(messages, list):
        return None
    out: List[JSONDict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            return None
        role = msg.get("role")
        content = msg.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            return None
        content = content.strip()
        if not content:
            return None
        out.append({"role": role, "content": content})
    if len(out) < 4 or out[0]["role"] != "user":
        return None
    for idx, msg in enumerate(out):
        expected = "user" if idx % 2 == 0 else "assistant"
        if msg["role"] != expected:
            return None
    return out


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")

