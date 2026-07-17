from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

@dataclass
class KBChunk:
    player_id: str
    lang: str
    text: str
    display_name: str
    raw_record: dict

def load_knowledge_base(path: str | Path) -> List[KBChunk]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found at {path}. Add player entries to "
            f"data/knowledge_base/players_kb.json (see the existing entries for the schema)."
        )

    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    chunks: List[KBChunk] = []
    for record in records:
        for lang in ("en", "fa"):
            name = record[f"name_{lang}"]
            position = record[f"position_{lang}"]
            club = record[f"club_{lang}"]
            team = record[f"national_team_{lang}"]
            bio = record[f"bio_{lang}"]
            stats = record.get("stats", {})

            if lang == "en":
                text = (
                    f"{name} plays as a {position} for {club} and the {team} national team. "
                    f"{bio} Career stats: {stats.get('caps', '?')} caps, "
                    f"{stats.get('goals', '?')} goals, {stats.get('assists', '?')} assists."
                )
            else:
                text = (
                    f"{name} در پست {position} برای {club} و تیم ملی {team} بازی می‌کند. "
                    f"{bio} آمار: {stats.get('caps', '?')} بازی ملی، "
                    f"{stats.get('goals', '?')} گل، {stats.get('assists', '?')} پاس گل."
                )

            chunks.append(KBChunk(
                player_id=record["id"], lang=lang, text=text,
                display_name=name, raw_record=record,
            ))
    return chunks
