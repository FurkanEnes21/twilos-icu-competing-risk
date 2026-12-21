"""TWILoS-ICU LLM benchmark v2 (revised design) - runs 100% locally through Ollama.

Cases: 24 h landmark cohorts (patients still in the ICU at 24 h), external direction:
  III->IV : 500 MIMIC-IV patients; few-shot examples from MIMIC-III training partition
  IV->III : 500 MIMIC-III patients; few-shot examples from MIMIC-IV training partition
Arms: zero-shot and similar-patient few-shot (k=10: 5 prolonged + 5 not, nearest neighbours).

Usage (Windows, Ollama running):
  python run_llm_benchmark_v2.py --models qwen2.5:7b,gemma3:4b,llama3:latest --arms fewshot,zeroshot
  python run_llm_benchmark_v2.py --limit 10      # timing test
Resumable: predictions are checkpointed every 25 cases in ./preds/.
"""
import argparse, json, re, time, urllib.request, urllib.error
from pathlib import Path
HERE = Path(__file__).resolve().parent
PRED = HERE / "preds"; PRED.mkdir(exist_ok=True)

SYSTEM = ("You are an experienced ICU physician. You receive a summary of the first 24 hours of an adult "
          "ICU stay of a patient who is still in the ICU at hour 24 and who survived to hospital discharge. "
          "Estimate the probability (0.00-1.00) that the total ICU length of stay will exceed 7 days. "
          "Values are mean (min-max) over the first 24 hours; variables not listed were not measured. "
          "Respond ONLY with JSON: {\"probability\": <number between 0 and 1>}.")

def trim_examples(examples, k):
    """Keep k examples, balanced: drop the last-listed prolonged and last-listed non-prolonged example in turn."""
    ex = list(examples)
    while len(ex) > k:
        for flag in (1, 0):
            idx = [i for i, e in enumerate(ex) if e["prolonged"] == flag]
            if idx and len(ex) > k: ex.pop(idx[-1])
    return ex

def prompt(case, arm, k=None):
    txt = (f"In the reference population about {case['source_prevalence']*100:.0f}% of such patients stay more than 7 days.\n\n")
    if arm == "fewshot":
        txt += "Similar reference patients with known outcomes:\n"
        exs = case["examples"] if k is None else trim_examples(case["examples"], k)
        for i, e in enumerate(exs, 1):
            txt += f"Example {i}: {e['text']}\nOutcome: {'ICU stay > 7 days' if e['prolonged'] else 'ICU stay <= 7 days'}\n\n"
    txt += f"Patient to assess: {case['case_text']}\n\nJSON:"
    return txt

def ask(model, text, arm, timeout=300):
    body = {"model": model, "system": SYSTEM, "prompt": text, "stream": False, "format": "json",
            "keep_alive": "30m",
            "options": {"temperature": 0.0, "seed": 42, "num_ctx": 8192 if arm == "fewshot" else 2048, "num_predict": 32}}
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    raw = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = json.loads(r.read().decode()).get("response", "")
            break
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code == 400 and "context length" in msg:
                return None, "TOO_LONG"          # identical retries cannot succeed; caller trims examples
            print(f"  ! HTTP {e.code} from Ollama (attempt {attempt+1}/3): {msg}", flush=True)
            time.sleep(5)
        except Exception as e:
            print(f"  ! {type(e).__name__}: {e} (attempt {attempt+1}/3)", flush=True); time.sleep(10)
    if raw is None:
        return None, "ERROR"
    try:
        v = float(json.loads(raw)["probability"])
    except Exception:
        # only accept a number that is explicitly labelled as the probability
        m = re.search(r'"?probability"?\s*[:=]\s*(\d*\.?\d+)', raw)
        if not m:
            return None, "INVALID"
        v = float(m.group(1))
    if v == v and v > 1 and v <= 100: v = v / 100.0      # model answered in percent
    return (min(max(v, 0.0), 1.0) if v == v else None), raw

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen2.5:7b,gemma3:4b,llama3:latest")
    ap.add_argument("--arms", default="fewshot,zeroshot")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cases = [json.loads(l) for l in open(HERE / "llm_cases_24h.jsonl", encoding="utf-8")]
    if a.limit: cases = cases[:a.limit // 2] + cases[500:500 + a.limit - a.limit // 2]
    for arm in a.arms.split(","):
        for model in a.models.split(","):
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
            ck = PRED / f"{safe}__{arm}.json"
            done = json.loads(ck.read_text()) if ck.exists() else {}
            t0 = time.time(); n = 0
            try:
              for c in cases:
                if c["case_id"] in done: continue
                k = len(c["examples"]) if arm == "fewshot" else 0
                p, raw = ask(model, prompt(c, arm), arm)
                while raw in ("TOO_LONG", "INVALID") and arm == "fewshot" and k > 2:
                    k -= 2                                   # drop one prolonged + one non-prolonged example
                    p, raw = ask(model, prompt(c, arm, k), arm)
                if raw in ("TOO_LONG", "INVALID"):
                    print(f"  ! {c['case_id']}: {raw} even with fewest examples, skipped", flush=True)
                    continue
                if k < len(c.get("examples", [])) and arm == "fewshot":
                    print(f"  - {c['case_id']}: no valid answer with all examples, used k={k}", flush=True)
                if p is None and raw == "ERROR":
                    continue
                done[c["case_id"]] = {"p": p, "raw": raw[:200], "k": k}; n += 1
                if n % 25 == 0 or a.limit:
                    ck.write_text(json.dumps(done))
                    rate = (time.time() - t0) / n
                    print(f"[{model} | {arm}] {len(done)}/{len(cases)}  {rate:.1f}s/case  ETA {rate*(len(cases)-len(done))/60:.0f} min", flush=True)
            finally:
                ck.write_text(json.dumps(done))          # also saves progress on Ctrl+C
            if arm == "fewshot":
                kfull = len(cases[0]["examples"])
                nt = sum(1 for v in done.values() if v.get("k", kfull) < kfull)
                if nt: print(f"[{model} | {arm}] {nt} case(s) used fewer than {kfull} examples (see 'k' in {ck.name})", flush=True)
            print(f"[{model} | {arm}] finished ({len(done)} cases)", flush=True)

if __name__ == "__main__":
    main()
