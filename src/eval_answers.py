"""Part (b): answers from qwen2.5:3b, resumable. Usage: eval_answers.py [retriever] [configs]"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import pandas as pd
import requests

from common import DATA, EVAL, OLLAMA_URL, READER_MODEL, RESULTS, SEED, environment, read_jsonl
from contexts import build_all
from metrics import bootstrap_ci, exact_match, f1_score

PROMPT = (
    "Answer the question using only the context below. "
    "Reply with a short answer of a few words, copied from the context. "
    "If the context does not contain the answer, reply with: unknown\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
)
RAW = RESULTS / "answers_raw.jsonl"


def ask(prompt: str) -> dict:
    r = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": READER_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "seed": SEED, "num_ctx": 4096, "num_predict": 32},
        },
        timeout=600,
    )
    r.raise_for_status()
    return r.json()


def clean(answer: str) -> str:
    return answer.strip().split("\n")[0].strip().rstrip(".")


def main() -> None:
    retriever = sys.argv[1] if len(sys.argv) > 1 else "dense"
    configs = (sys.argv[2] if len(sys.argv) > 2 else "A,B,C,D").split(",")
    questions = [q for q in read_jsonl(EVAL / "questions.jsonl") if q["in_answer_subset"]]
    rankings = json.loads((DATA / "rankings.json").read_text())
    c100 = {c["chunk_id"]: c for c in read_jsonl(DATA / "chunks_100.jsonl")}
    c300 = {c["chunk_id"]: c for c in read_jsonl(DATA / "chunks_300.jsonl")}
    neigh = {(c["article_id"], c["idx"]): cid for cid, c in c100.items()}

    done = set()
    if RAW.exists():
        done = {(r["retriever"], r["config"], r["id"]) for r in read_jsonl(RAW)}
    RESULTS.mkdir(exist_ok=True)
    with RAW.open("a", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            ctx = build_all(rankings["100"][retriever][q["id"]], rankings["300"][retriever][q["id"]], c100, neigh)
            for cfg in configs:
                if (retriever, cfg, q["id"]) in done:
                    continue
                chunks = c300 if cfg == "E" else c100
                context = "\n\n".join(chunks[cid]["text"] for cid in ctx[cfg])
                t0 = time.time()
                res = ask(PROMPT.format(context=context, question=q["question"]))
                pred = clean(res["response"])
                row = {
                    "retriever": retriever,
                    "config": cfg,
                    "id": q["id"],
                    "hard": q["hard"],
                    "question": q["question"],
                    "answers": q["answers"],
                    "prediction": pred,
                    "em": exact_match(pred, q["answers"]),
                    "f1": round(f1_score(pred, q["answers"]), 4),
                    "prompt_tokens": res.get("prompt_eval_count"),
                    "latency_s": round(time.time() - t0, 2),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{i}/{len(questions)}] {cfg} em={row['em']:.0f} {row['latency_s']}s  {pred[:40]!r}", flush=True)

    df = pd.DataFrame(read_jsonl(RAW))
    out = []
    for (ret, cfg), g in df.groupby(["retriever", "config"], sort=True):
        em_lo, em_hi = bootstrap_ci(g.em)
        f1_lo, f1_hi = bootstrap_ci(g.f1)
        out.append({
            "retriever": ret, "config": cfg, "n": len(g),
            "em": round(g.em.mean(), 3), "em_ci_low": round(em_lo, 3), "em_ci_high": round(em_hi, 3),
            "f1": round(g.f1.mean(), 3), "f1_ci_low": round(f1_lo, 3), "f1_ci_high": round(f1_hi, 3),
            "unknown_rate": round((g.prediction.str.lower() == "unknown").mean(), 3),
            "mean_prompt_tokens": round(g.prompt_tokens.mean(), 1),
            "total_prompt_tokens": int(g.prompt_tokens.sum()),
            "median_latency_s": round(g.latency_s.median(), 2),
        })
    summary = pd.DataFrame(out)
    with (RESULTS / "answers_summary.csv").open("w") as f:
        f.write(f"# {json.dumps(environment())}\n")
        summary.to_csv(f, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
