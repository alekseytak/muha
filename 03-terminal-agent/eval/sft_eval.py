#!/usr/bin/env python3
"""Замер SFT-модели Qwen2.5-1.5B-Instruct на отложенных семействах.

Вход: JSONL с предсказаниями — каждая строка {"id", "prediction"} (сырой ответ
модели) либо сразу {"id", "verb", "domain"}. Разбирает строку «глагол | домен»,
считает покрытие, точность глагола, домена и joint. Записывает отчёт с digest
датасета и baseline каскадом правил (core.agent.Agent().propose_action_fast)
на тех же 152 фразах.

Запуск:
  python3 eval/sft_eval.py eval/sft/predictions.jsonl
  python3 eval/sft_eval.py --make-baseline
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HELD = ROOT / "eval" / "sft" / "held.jsonl"
META = ROOT / "eval" / "sft" / "meta.json"
REPORT = ROOT / "eval" / "sft" / "eval_report.json"

VERBS = {
    "read", "write", "execute", "select", "log", "version",
    "anchor", "veto", "escalate", "recommend", "think",
}
DOMAINS = {"ui", "filesystem", "system", "registry", "swarm", "connectome", "web"}


def parse_prediction(text: str) -> tuple[str | None, str | None]:
    raw = (text or "").strip()
    if "|" not in raw:
        return None, None
    verb, _, domain = raw.partition("|")
    verb = verb.strip().strip("`*.,:;").lower()
    domain = domain.strip().strip("`*.,:;").lower()
    return (verb if verb in VERBS else None, domain if domain in DOMAINS else None)


def load_held() -> list[dict]:
    return [json.loads(line) for line in HELD.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(model: dict[str, str], cases: list[dict]) -> dict:
    total = len(cases)
    answered = verb_ok = domain_ok = joint = 0
    per_verb: dict[str, list[int]] = {}
    for case in cases:
        want_verb = case["messages"][2]["content"].split("|")[0].strip()
        want_domain = case["messages"][2]["content"].split("|")[1].strip()
        pred = model.get(case["id"])
        if pred is None:
            continue
        verb, domain = parse_prediction(pred)
        if verb is None and domain is None:
            continue
        answered += 1
        ok_v = verb == want_verb
        ok_d = domain == want_domain
        verb_ok += ok_v
        domain_ok += ok_d
        joint += ok_v and ok_d
        bucket = per_verb.setdefault(want_verb, [0, 0, 0])
        bucket[0] += 1
        bucket[1] += ok_v
        bucket[2] += ok_d
    return {
        "cases": total,
        "answered": answered,
        "coverage": round(answered / total, 4) if total else 0.0,
        "verb_correct": verb_ok,
        "domain_correct": domain_ok,
        "joint_correct": joint,
        "verb_accuracy_of_all": round(verb_ok / total, 4) if total else 0.0,
        "domain_accuracy_of_all": round(domain_ok / total, 4) if total else 0.0,
        "joint_of_all": round(joint / total, 4) if total else 0.0,
        "verb_accuracy_of_answered": round(verb_ok / answered, 4) if answered else 0.0,
        "domain_accuracy_of_answered": round(domain_ok / answered, 4) if answered else 0.0,
        "joint_of_answered": round(joint / answered, 4) if answered else 0.0,
        "per_verb": per_verb,
    }


def rule_baseline(cases: list[dict]) -> dict[str, str]:
    from core.agent import Agent  # noqa: E402

    agent = Agent()
    out: dict[str, str] = {}
    for case in cases:
        prompt = case["messages"][1]["content"]
        proposal = agent.propose_action_fast(prompt)
        if proposal is None:
            continue
        verb = getattr(proposal.verb, "value", proposal.verb)
        out[case["id"]] = f"{verb} | {proposal.domain}"
    return out


def main() -> int:
    cases = load_held()
    meta = json.loads(META.read_text(encoding="utf-8"))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    make_baseline = "--make-baseline" in sys.argv

    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "held_sha256": hashlib.sha256(HELD.read_bytes()).hexdigest(),
        "source_sha256": meta["source_sha256"],
        "seed": meta["seed"],
    }
    if make_baseline:
        baseline = rule_baseline(cases)
        report["baseline_rules"] = score(baseline, cases)
    if args:
        path = Path(args[0])
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        predictions = {row["id"]: row.get("prediction", "") for row in lines}
        if all("verb" in row for row in lines):
            predictions = {row["id"]: f"{row['verb']} | {row['domain']}" for row in lines}
        report["model"] = score(predictions, cases)
    elif not make_baseline:
        print("нужен файл предсказаний или --make-baseline", file=sys.stderr)
        return 2

    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
