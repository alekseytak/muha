#!/usr/bin/env python3
"""Собирает SFT-датасет (chatml JSONL) из distill-корпуса для дообучения
Qwen2.5-1.5B-Instruct (Soup) на задачу «глагол | домен».

Деление — ПО СЕМЕЙСТВАМ, как в eval/train_distill.py: чётные семейства идут
в обучение, нечётные (152 фразы, 14 невиданных семейств) — отложенный контроль.
Ни holdout, ни probe, ни gold в обучение не попадают.

Формат ответа — «глагол | домен» (как в метках учителя eval/label_cases.py),
потому что модель учится именно классификации глагола и домена, а не полному
действию агента.

Запуск: python3 eval/sft_prepare.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SRC = ROOT / "eval" / "cases_distill.json"
OUT_DIR = ROOT / "eval" / "sft"
SEED = 20260101

SYSTEM = (
    "Ты разметчик команд терминального агента. Для каждой фразы верни глагол "
    "действия и домен.\n"
    "Допустимые глаголы: read, write, execute, select, log, version, anchor, "
    "veto, escalate, recommend, think.\n"
    "Допустимые домены: ui, filesystem, system, registry, swarm, connectome, web.\n"
    "Формат ответа — строго одна строка, без пояснений: глагол | домен\n"
    "Пример: read | filesystem"
)


def split_by_family(cases: list) -> tuple:
    """Чётные семейства — обучение, нечётные — отложенный контроль."""
    families = sorted({case["family"] for case in cases})
    train_families = {name for index, name in enumerate(families) if index % 2 == 0}
    train = [case for case in cases if case["family"] in train_families]
    held = [case for case in cases if case["family"] not in train_families]
    return train, held


def row(case: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": case["prompt"]},
            {
                "role": "assistant",
                "content": f"{case['verbs'][0]} | {case['domains'][0]}",
            },
        ],
        "id": case["id"],
        "family": case["family"],
    }


def main() -> int:
    payload = json.loads(SRC.read_text(encoding="utf-8"))
    cases = [case for case in payload["cases"] if case.get("verbs") and case.get("domains")]
    train, held = split_by_family(cases)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = OUT_DIR / "train.jsonl"
    held_path = OUT_DIR / "held.jsonl"
    train_path.write_text(
        "".join(json.dumps(row(case), ensure_ascii=False) + "\n" for case in train),
        encoding="utf-8",
    )
    held_path.write_text(
        "".join(json.dumps(row(case), ensure_ascii=False) + "\n" for case in held),
        encoding="utf-8",
    )

    meta = {
        "source": SRC.name,
        "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
        "seed": SEED,
        "system_prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
        "train_cases": len(train),
        "held_cases": len(held),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "held_sha256": hashlib.sha256(held_path.read_bytes()).hexdigest(),
        "split": "families, even=train, odd=held",
        "target_format": "verb | domain",
    }
    (OUT_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
