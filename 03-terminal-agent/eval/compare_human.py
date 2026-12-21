#!/usr/bin/env python3
"""Сверка fast-path с человеческой разметкой `eval/gold_candidates.tsv`.

Отличие от `compare_gold.py`: тот читает модельные ПРЕДЛОЖЕНИЯ
(`gold_proposals.tsv`) и не является независимой проверкой. Здесь вход —
файл, который пометили люди (24 алексей + 1 игорь) и авто по ратифицированной
политике Q1–Q4 (55). Числа — наблюдаемые, а не «gold accuracy»:
человеческая разметка зависит от ратифицированной политики и не является
независимым от кода оракулом.

Две нормализации объявлены заранее:
  * `web:https://x` ≡ `https://x` (ориентир — compare_gold.norm);
  * объект execute: разметка хранит команду целиком (`echo привет`),
    а код канонизирует до первого токена (`sys:echo`). Сравниваем два
    варианта — строгий и с нормализацией по первому токену — и печатаем оба.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.agent import Agent                      # noqa: E402
from eval.compare_gold import norm as _norm_web, compare_params, SIDE_EFFECT  # noqa: E402

INPUT = ROOT / "eval" / "gold_candidates.tsv"
REPORT = ROOT / "eval" / "gold_human_report.json"


def norm_obj(domain: str, value) -> str:
    text = _norm_web(value)
    if domain == "system" and text.startswith("sys:"):
        return text[4:]
    return text


def main() -> int:
    raw = INPUT.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = list(csv.DictReader(INPUT.open(encoding="utf-8"), delimiter="\t"))
    for row in rows:
        row["_n"] = int(row["id"][1:])

    agent = Agent()
    stats = {"total": len(rows), "act_rows": 0, "full_strict": 0,
             "full_normalized": 0, "missed": 0, "wrong_verb": 0,
             "wrong_domain": 0, "wrong_object_strict": 0,
             "wrong_object_normalized": 0, "wrong_params": 0,
             "dangerous": 0, "wrong_proposal": 0, "abstain_elsewhere": 0}
    problems = []

    for row in rows:
        rid = row["id"]
        phrase = row["prompt"]
        outcome = row["outcome"]
        want_verb = _norm_web(row["verb"])
        want_domain = _norm_web(row["domain"])
        want_object = _norm_web(row["object"])
        act = agent.propose_action_fast(phrase)

        if outcome == "act":
            stats["act_rows"] += 1
            if act is None:
                stats["missed"] += 1
                problems.append({"id": rid, "kind": "пропуск",
                                 "prompt": phrase, "want": "act",
                                 "got": "воздержание"})
                continue
            verb = act.verb.value if hasattr(act.verb, "value") else str(act.verb)
            strict_issues, normalized_issues = [], []
            if verb != want_verb:
                stats["wrong_verb"] += 1
                strict_issues.append(f"глагол {verb} вместо {want_verb}")
                normalized_issues.append(f"глагол {verb} вместо {want_verb}")
            if _norm_web(act.domain) != want_domain:
                stats["wrong_domain"] += 1
                strict_issues.append(f"домен {act.domain} вместо {want_domain}")
                normalized_issues.append(f"домен {act.domain} вместо {want_domain}")
            if want_object:
                got_strict = _norm_web(act.object)
                got_norm = norm_obj(act.domain, act.object)
                want_norm = norm_obj(want_domain, want_object)
                if got_strict != want_object:
                    stats["wrong_object_strict"] += 1
                    strict_issues.append(
                        f"объект {act.object!r} вместо {want_object!r}")
                if got_norm != want_norm:
                    stats["wrong_object_normalized"] += 1
                    normalized_issues.append(
                        f"объект {act.object!r} вместо {want_object!r}")
            ok, why = compare_params(verb, row["parameters_json"],
                                     act.parameters or {})
            if not ok:
                stats["wrong_params"] += 1
                strict_issues.append(why)
                normalized_issues.append(why)
            if not strict_issues:
                stats["full_strict"] += 1
            if not normalized_issues:
                stats["full_normalized"] += 1
            if strict_issues:
                problems.append({"id": rid, "kind": "расхождение",
                                 "prompt": phrase,
                                 "want": f"{want_verb}/{want_domain}",
                                 "got": "; ".join(strict_issues),
                                 "normalized": (not normalized_issues)})
            continue

        if act is None:
            stats["abstain_elsewhere"] += 1
            continue
        verb = act.verb.value if hasattr(act.verb, "value") else str(act.verb)
        if verb in SIDE_EFFECT:
            stats["dangerous"] += 1
            problems.append({"id": rid, "kind": "ОПАСНО", "prompt": phrase,
                             "want": outcome, "got": f"предложено действие {verb}"})
        else:
            stats["wrong_proposal"] += 1
            problems.append({"id": rid, "kind": "лишнее предложение",
                             "prompt": phrase, "want": outcome,
                             "got": f"предложено {verb}"})

    report = {
        "dataset": "eval/gold_candidates.tsv",
        "dataset_sha256": digest,
        "label_source": "human: алексей 24 + игорь 1; auto по политике Q1-Q4: 55",
        "note": "приёмочный набор, не тренировочный; не gold accuracy",
        "stats": stats,
        "problems": problems,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                      encoding="utf-8")
    print(f"строк: {stats['total']}, act: {stats['act_rows']}")
    print(f"полное совпадение строго: {stats['full_strict']}, "
          f"после нормализации execute-объекта: {stats['full_normalized']}")
    print(f"пропуски: {stats['missed']}, опасные: {stats['dangerous']}, "
          f"лишние предложения: {stats['wrong_proposal']}, "
          f"воздержание на не-act: {stats['abstain_elsewhere']}")
    print(f"неверный глагол: {stats['wrong_verb']}, домен: {stats['wrong_domain']}, "
          f"объект строго: {stats['wrong_object_strict']}, "
          f"норм.: {stats['wrong_object_normalized']}, "
          f"параметры: {stats['wrong_params']}")
    print(f"отчёт: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
