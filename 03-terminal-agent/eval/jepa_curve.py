#!/usr/bin/env python3
"""JEPA-кривая: learned (Qwen2.5-1.5B+LoRA, Soup) vs правила (propose_action_fast)
по объёму обучающей выборки. Сплиты:
  S2 (prereg, семьи): held 152 фиксирован, train = первые N строк train.jsonl (N=100, 177)
  S1 (random, seed 20260101): held 80, train 249 → N=100, 200, 249
Правило решения (зафиксировано ДО прогона): голова «догнала» правила на сплите,
если joint_of_all(модель) >= joint_of_all(правила) на том же held.
Объёмы 400/800 недостижимы: в cases_distill.json 329 фраз.
"""
import json, random, subprocess, sys, time
from pathlib import Path

ROOT = Path("/content/muha/03-terminal-agent")
SFT = ROOT / "eval" / "sft"
SEED = 20260101
VERBS = {"read","write","execute","select","log","version","anchor","veto","escalate","recommend","think"}
DOMAINS = {"ui","filesystem","system","registry","swarm","connectome","web"}
sys.path.insert(0, str(ROOT))
from eval.sft_prepare import SYSTEM, row  # noqa: E402

payload = json.loads((ROOT/"eval"/"cases_distill.json").read_text(encoding="utf-8"))
(ROOT/"soup_sft.yaml").write_text("""base: Qwen/Qwen2.5-1.5B-Instruct
task: sft
data:
  train: ./eval/sft/train.jsonl
  format: chatml
  val_split: 0.0
  max_length: 512
  train_on_responses_only: true
training:
  epochs: 3
  lr: 2e-5
  batch_size: auto
  gradient_accumulation_steps: 4
  seed: 20260101
  lora:
    r: 16
    alpha: 32
  quantization: 4bit
output: ./sft_out
""", encoding="utf-8")
cases = [c for c in payload["cases"] if c.get("verbs") and c.get("domains")]
assert len(cases) == 329, len(cases)
rng = random.Random(SEED)
shuffled = cases[:]
rng.shuffle(shuffled)
S1_held, S1_train = shuffled[:80], shuffled[80:]

def to_rows(cases):
    return [row(c) if "messages" not in c else c for c in cases]

def write_split(train_cases, held_cases):
    SFT.mkdir(parents=True, exist_ok=True)
    (SFT/"train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in to_rows(train_cases)), encoding="utf-8")
    (SFT/"held.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in to_rows(held_cases)), encoding="utf-8")

def sh(cmd, **kw):
    r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(f"[FAIL rc={r.returncode}] {cmd}\n{r.stdout[-800:]}\n{r.stderr[-800:]}", flush=True)
        raise SystemExit(1)
    return r.stdout

def train(n):
    sh("soup train --config soup_sft.yaml --yes")
    return sh("ls sft_out/")

def infer(rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    base_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(base_id)
    model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="cuda:0")
    model = PeftModel.from_pretrained(model, str(ROOT/"sft_out"))
    model.eval()
    preds = {}
    for r in rows:
        msgs = r["messages"][:2]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
        preds[r["id"]] = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    del model
    torch.cuda.empty_cache()
    return preds

def parse(text):
    raw = (text or "").strip()
    if "|" not in raw: return None, None
    v, _, d = raw.partition("|")
    v = v.strip().strip("`*.,:;").lower(); d = d.strip().strip("`*.,:;").lower()
    return (v if v in VERBS else None, d if d in DOMAINS else None)

def joint(preds, rows):
    ok = 0
    for r in rows:
        exp = r["messages"][2]["content"]
        v, d = parse(preds.get(r["id"], ""))
        ev, _, ed = exp.partition("|")
        ok += (v == ev.strip().lower() and d == ed.strip().lower())
    return ok / len(rows)

def baseline_joint(rows):
    from core.agent import Agent
    agent = Agent(config_path=str(ROOT/'config.yaml')); ok = 0
    for r in rows:
        p = agent.propose_action_fast(r["messages"][1]["content"])
        exp = r["messages"][2]["content"]; ev, _, ed = exp.partition("|")
        if p is None: continue
        v = getattr(p.verb, "value", p.verb)
        ok += (v == ev.strip().lower() and p.domain == ed.strip().lower())
    return ok / len(rows)

results = []
# S2: prereg family split via sft_prepare.py (writes train 177 / held 152)
sh("python3 eval/sft_prepare.py")
s2_held = [json.loads(l) for l in (SFT/"held.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
s2_train = [json.loads(l) for l in (SFT/"train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
assert len(s2_held) == 152 and len(s2_train) == 177, (len(s2_held), len(s2_train))
for n in (100, 177):
    write_split(s2_train[:n], s2_held)
    t0 = time.time(); train(n)
    preds = infer(s2_held)
    bj = baseline_joint(s2_held); mj = joint(preds, s2_held)
    results.append({"split":"S2-families","held":152,"n":n,"rules":round(bj,4),"model":round(mj,4),"caught":mj>=bj,"secs":round(time.time()-t0)})
    print("RESULT", results[-1], flush=True)

# S1: random split held 80
write_split(S1_train, S1_held)
for n in (100, 200, 249):
    write_split(S1_train[:n], S1_held)
    t0 = time.time(); train(n)
    preds = infer(S1_held)
    bj = baseline_joint(S1_held); mj = joint(preds, S1_held)
    results.append({"split":"S1-random","held":80,"n":n,"rules":round(bj,4),"model":round(mj,4),"caught":mj>=bj,"secs":round(time.time()-t0)})
    print("RESULT", results[-1], flush=True)

print("=== FINAL ===")
print(json.dumps({"seed":SEED,"results":results,"note":"400/800 blocked: dataset 329 cases"}, flush=True))
