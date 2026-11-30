"""Load the labeled examples and glossary the retriever searches."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from moodrag import LABELS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    label: str
    note: str = ""


@dataclass(frozen=True)
class GlossaryEntry:
    term: str
    polarity: str  # positive | negative | neutral | ambiguous
    kind: str      # slang | emoji | hedge | intensifier | contrast | sarcasm_cue | negative_situation
    note: str


def load_examples(path: Optional[Path] = None) -> List[Example]:
    path = path or DATA_DIR / "knowledge_base.json"
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["examples"]
    examples = [Example(e["id"], e["text"], e["label"], e.get("note", "")) for e in raw]
    for ex in examples:
        if ex.label not in LABELS:
            raise ValueError(f"Example {ex.id} has unknown label {ex.label!r}")
    if len({ex.id for ex in examples}) != len(examples):
        raise ValueError("Duplicate example ids in knowledge base")
    return examples


def load_glossary(path: Optional[Path] = None) -> List[GlossaryEntry]:
    path = path or DATA_DIR / "glossary.json"
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["entries"]
    return [GlossaryEntry(e["term"].lower(), e["polarity"], e["kind"], e["note"]) for e in raw]
