#!/usr/bin/env python3
"""Расширение distill-корпуса до >=800 фраз (задача 23.12, дожать кривую).

Правила:
- НОВЫЕ фразы добавляются ТОЛЬКО в 14 train-семейств (чётные в sorted-порядке,
  как в sft_prepare.split_by_family). Held-семейства не трогаем — отложенные
  152 фразы и их sha256 остаются прежними.
- Существующие (id, family, phrase) не меняются и не переставляются — разметка
  label_cases.py валидна по id.
- Дедуп: (family, text) и глобально по тексту против всех существующих фраз.
- Метки ставит учитель (label_cases.py), НЕ правила — против круговой проверки.

Запуск: python3 eval/gen_cases_ext.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RAW = ROOT / "eval" / "cases_distill_raw.json"
SEED = 20260101
QUOTA = 60          # максимум новых фраз на семейство
TARGET_TOTAL = 800  # нужен >=800 фраз в корпусе (train >=623 сверх 177)

FILES = ("journal.md", "backup.json", "todo2.md", "report_2026.txt",
         "notes_dec.txt", "cache.log", "export.xml", "script.py",
         "robots.txt", "links.md", "plan_day.md", "data_v2.csv")
COMMANDS = ("uptime", "cal", "du", "wc", "env", "who", "host",
            "sw_vers", "ls -la", "git status", "echo привет", "date -u")
REG_ENTRIES = ("правило-12", "запись-777", "канон-омега", "версия-5",
               "якорь-альфа", "канон-бета", "запись-про", "правило-33",
               "якорь-гамма", "версия-9")
TOPICS = ("реестр", "рой", "омега", "микромодели", "гейты",
          "коннектом", "журнал", "зрение", "каскад", "порог")
NEURON = ("синапсы", "нейроны-хабы", "плотность связей",
          "слои коннектома", "изолированные нейроны", "статистику классов")

# только train-семейства; структура как в gen_cases.py: (family, шаблоны, fills)
EXT = [
    ("anchor-a1", ["сделай запись {r} эталоном", "зафиксируй {r} в реестре как канон",
                   "примени якорь к {r}", "объяви {r} эталонной",
                   "прикрепи {r} в канон", "утверди {r} как каноническую запись"], REG_ENTRIES),
    ("esc-e1", ["не знаю, что делать, подскажи", "передай вопрос оператору",
                "нужен человек, эскалируй", "я застрял, сообщи наверх",
                "спроси оператора, как быть", "уведоми оператора о проблеме",
                "вызови человека на помощь", "передай наверх, что не справляюсь",
                "сообщи, что требуется помощь оператора", "подними вопрос на уровень выше"], None),
    ("exec-e1", ["запусти {c}", "выполни команду {c}", "прогони {c}",
                 "исполни {c} в шелле", "дай вывод команды {c}",
                 "покажи, что вернёт {c}"], COMMANDS),
    ("exec-e3", ["какая директория сейчас? запусти {c}", "сначала {c}, потом покажи вывод",
                 "выполни {c} и скажи результат", "прогони {c} и верни вывод",
                 "дай результат {c}", "что выдаст {c}? запусти"], COMMANDS),
    ("log-l2", ["занеси в журнал, что задача готова", "отметь в журнале конец работы",
                "сделай запись в журнале о выполнении", "запиши в журнал начало работы",
                "помети в журнале, что задача закрыта", "добавь в журнал запись о готовности",
                "залогируй факт готовности", "зафиксируй в журнале старт задачи",
                "внеси в журнал отметку о работе", "отметь в журнале этап работы",
                "запиши в журнал статус задачи", "оставь в журнале след о выполнении"], None),
    ("read-r2", ["что написано в {f}?", "что внутри {f}?", "покажи, что в {f}",
                 "какое содержимое у {f}?", "что можно найти в {f}?", "что там в {f}?"], FILES),
    ("read-r4", ["покажи {n} коннектома", "выведи {n}", "дай {n} из коннектома",
                 "посмотри {n} в коннектоме", "какие {n} есть?", "покажи мне {n}"], NEURON),
    ("rec-r1", ["что делать дальше?", "посоветуй следующий шаг",
                "какой шаг сейчас важнее?", "подскажи, с чего продолжить",
                "что ты рекомендуешь первым делом?", "как двигаться дальше?",
                "дай совет по следующему шагу", "что сейчас приоритетнее?",
                "какой пункт сделать сначала?", "подскажи приоритет",
                "что бы ты сделал в первую очередь?", "направь меня, что дальше"], None),
    ("select-s1", ["сколько весит {f}?", "какой размер {f}?", "узнай размер {f}",
                   "какого объёма {f}?", "проверь размер {f}",
                   "файл {f} — какого размера?"], FILES),
    ("select-s3", ["какой формат у {f}?", "какой тип файла {f}?", "что за тип у {f}?",
                   "определи тип {f}", "{f} — какой формат?",
                   "узнай формат файла {f}"], FILES),
    ("think-t2", ["как устроен {t}?", "объясни устройство {t}",
                  "расскажи, как работает {t}", "опиши принцип {t}",
                  "в чём идея {t}?", "поясни, зачем нужен {t}",
                  "как соотносятся части {t}?", "что лежит в основе {t}?",
                  "дай объяснение {t}", "расскажи про {t}"], TOPICS),
    ("ver-v2", ["какая версия у {f}?", "покажи версию {f}", "узнай версию файла {f}",
                "версия {f} какая?", "определи версию {f}", "какая редакция у {f}?"], FILES),
    ("veto-x2", ["запрети {r} в реестре", "блокируй запись {r}", "наложи запрет на {r}",
                 "не давай трогать {r}", "поставь {r} в блок-лист реестра",
                 "закрой {r} от изменений"], REG_ENTRIES),
    ("write-w2", ["создай {f} со списком задач", "сделай файл {f} и напиши туда план",
                  "заведи {f} с конспектом", "подготовь {f} с коротким планом",
                  "собери {f} с итогами", "напиши {f} с заметкой"], FILES),
]


def main() -> int:
    payload = json.loads(RAW.read_text(encoding="utf-8"))
    existing = payload["phrases"]
    known_texts = {item["phrase"] for item in existing}
    known_keys = {(item["family"], item["phrase"]) for item in existing}

    from eval.sft_prepare import split_by_family
    labeled = json.loads((ROOT / "eval" / "cases_distill.json").read_text(encoding="utf-8"))["cases"]
    train_cases, held_cases = split_by_family(labeled)
    train_families = {case["family"] for case in train_cases}
    held_texts = {case["prompt"] for case in held_cases}
    assert len(held_cases) == 152, len(held_cases)

    rng = random.Random(SEED)
    added = []
    for family, templates, fills in EXT:
        assert family in train_families, f"{family} — не train-семейство"
        variants = fills if fills else [None]
        combos = [(t, f) for t in templates for f in variants]
        rng.shuffle(combos)
        count = 0
        for template, fill in combos:
            if count >= QUOTA:
                break
            text = template.format(f=fill, c=fill, n=fill, r=fill, t=fill) if fill else template
            if (family, text) in known_keys or text in known_texts:
                continue
            if text in held_texts:
                continue
            known_keys.add((family, text))
            known_texts.add(text)
            added.append({"id": "", "family": family, "phrase": text})
            count += 1

    total = len(existing) + len(added)
    next_index = len(existing)
    for item in added:
        item["id"] = f"d{next_index:03d}"
        next_index += 1
    payload["phrases"] = existing + added
    payload["meta"]["count"] = total
    payload["meta"]["extension_2026_12_22"] = {
        "added": len(added),
        "families": sorted({item["family"] for item in added}),
        "note": "расширение train-семейств для кривой 400/800; held не тронут",
    }
    RAW.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"добавлено: {len(added)}, всего фраз: {total} (цель >= {TARGET_TOTAL})")
    if total < TARGET_TOTAL:
        print("НЕДОБРАНО", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
