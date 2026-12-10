"""Part (a): retrieval metrics for configs A-E. Pass 'boundary' to score the boundary set."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

import numpy as np
import pandas as pd

from common import DATA, EVAL, RESULTS, environment, read_jsonl
from contexts import build_all, context_tokens
from metrics import answer_in_context, bootstrap_ci, mcnemar_exact, paired_bootstrap_diff

CONFIGS = ["A", "B", "C", "D", "E"]
LABELS = {
    "A": "top-5",
    "B": "top-5 + ±1 neighbours",
    "C": "top-k, tokens matched to B",
    "D": "top-15",
    "E": "top-5, 3x larger chunks",
}
def subsets(df: pd.DataFrame):
    return (("all", df), ("hard", df[df.hard]), ("boundary", df[df.boundary]), ("low_overlap", df[df.low_overlap]))


PAIRS = [("B", "C"), ("B", "A"), ("B", "D"), ("C", "D"), ("B", "E")]


def per_question(qfile: str) -> pd.DataFrame:
    questions = read_jsonl(EVAL / qfile)
    rankings = json.loads((DATA / "rankings.json").read_text())
    c100 = {c["chunk_id"]: c for c in read_jsonl(DATA / "chunks_100.jsonl")}
    c300 = {c["chunk_id"]: c for c in read_jsonl(DATA / "chunks_300.jsonl")}
    neigh = {(c["article_id"], c["idx"]): cid for cid, c in c100.items()}
    tok100 = {k: v["n_tokens"] for k, v in c100.items()}
    tok300 = {k: v["n_tokens"] for k, v in c300.items()}
    rows = []
    for retriever in rankings["100"]:
        for q in questions:
            ctx = build_all(rankings["100"][retriever][q["id"]], rankings["300"][retriever][q["id"]], c100, neigh)
            for cfg in CONFIGS:
                ids = ctx[cfg]
                chunks, tok, gold = (c300, tok300, q["gold_chunk_300"]) if cfg == "E" else (c100, tok100, q["gold_chunk"])
                rows.append(
                    {
                        "retriever": retriever,
                        "config": cfg,
                        "id": q["id"],
                        "hard": q["hard"],
                        "boundary": q["answer_sentence_split"] or q["answer_spans_chunks"],
                        "low_overlap": q["low_overlap"],
                        "answer_in_context": answer_in_context(q["answers"], ids, chunks),
                        "gold_chunk_recall": gold in ids,
                        "n_chunks": len(ids),
                        "context_tokens": context_tokens(ids, tok),
                        "chunk_ids": " ".join(ids),
                    }
                )
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for subset, part in subsets(df):
        for (ret, cfg), g in part.groupby(["retriever", "config"], sort=False):
            aic = g.answer_in_context.astype(float).to_numpy()
            rec = g.gold_chunk_recall.astype(float).to_numpy()
            a_lo, a_hi = bootstrap_ci(aic)
            r_lo, r_hi = bootstrap_ci(rec)
            mean_tok = g.context_tokens.mean()
            out.append(
                {
                    "retriever": ret,
                    "config": cfg,
                    "label": LABELS[cfg],
                    "subset": subset,
                    "n": len(g),
                    "answer_in_context": round(aic.mean(), 3),
                    "aic_ci_low": round(a_lo, 3),
                    "aic_ci_high": round(a_hi, 3),
                    "gold_chunk_recall": round(rec.mean(), 3),
                    "recall_ci_low": round(r_lo, 3),
                    "recall_ci_high": round(r_hi, 3),
                    "mean_tokens": round(mean_tok, 1),
                    "median_tokens": float(g.context_tokens.median()),
                    "mean_chunks": round(g.n_chunks.mean(), 2),
                    "aic_per_1k_tokens": round(aic.mean() / mean_tok * 1000, 3),
                }
            )
    return pd.DataFrame(out)


def pairs(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for subset, part in subsets(df):
        for ret, g in part.groupby("retriever", sort=False):
            wide = {cfg: g[g.config == cfg].set_index("id").sort_index() for cfg in CONFIGS}
            for a, b in PAIRS:
                for metric in ("answer_in_context", "gold_chunk_recall"):
                    x, y = wide[a][metric].to_numpy(), wide[b][metric].to_numpy()
                    mc = mcnemar_exact(x, y)
                    bs = paired_bootstrap_diff(x.astype(float), y.astype(float))
                    out.append(
                        {
                            "retriever": ret,
                            "subset": subset,
                            "comparison": f"{a} vs {b}",
                            "metric": metric,
                            "n": len(x),
                            "diff": round(bs["diff"], 3),
                            "diff_ci_low": round(bs["ci_low"], 3),
                            "diff_ci_high": round(bs["ci_high"], 3),
                            "only_first": mc["a_only"],
                            "only_second": mc["b_only"],
                            "mcnemar_p": round(mc["p_value"], 4),
                            "mean_token_diff": round(
                                wide[a].context_tokens.mean() - wide[b].context_tokens.mean(), 1
                            ),
                        }
                    )
    return pd.DataFrame(out)


def chart(summary: pd.DataFrame, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink, ink2, grid = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    s = summary[summary.subset == "all"]
    rets = list(dict.fromkeys(s.retriever))
    fig, axes = plt.subplots(1, len(rets), figsize=(4.2 * len(rets), 4.0), sharey=True, sharex=True)
    for ax, ret in zip(np.atleast_1d(axes), rets):
        g = s[s.retriever == ret].set_index("config")
        for cfg in CONFIGS:
            r = g.loc[cfg]
            color = orange if cfg in ("B", "C") else blue
            ax.errorbar(
                r.mean_tokens, r.answer_in_context,
                yerr=[[r.answer_in_context - r.aic_ci_low], [r.aic_ci_high - r.answer_in_context]],
                fmt="o", ms=8, color=color, ecolor=color, elinewidth=2, capsize=0,
                markeredgecolor="white", markeredgewidth=2, zorder=3,
            )
            ax.annotate(cfg, (r.mean_tokens, r.answer_in_context), xytext={"B": (8, 2), "C": (8, -12)}.get(cfg, (8, -4)),
                        textcoords="offset points", color=ink, fontsize=10)
        ax.set_title(ret, color=ink, fontsize=11, loc="left")
        ax.set_xlabel("mean context tokens per question", color=ink2, fontsize=9)
        ax.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=ink2, labelsize=8)
    np.atleast_1d(axes)[0].set_ylabel("answer-in-context rate", color=ink2, fontsize=9)
    fig.suptitle(
        f"Answer-in-context vs context size ({title}, 95% bootstrap CI)\n"
        "A top-5 · B top-5 + ±1 neighbours · C top-k matched to B's tokens · D top-15 · E top-5 of 3x chunks",
        color=ink, fontsize=10, x=0.01, ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")


def main(qfile: str = "questions.jsonl", tag: str = "") -> None:
    RESULTS.mkdir(exist_ok=True)
    env = environment()
    (RESULTS / "environment.json").write_text(json.dumps(env, indent=2))
    df = per_question(qfile)
    df.to_csv(RESULTS / f"retrieval_per_question{tag}.csv", index=False)
    summary = summarise(df)
    pr = pairs(df)
    note = f"# {json.dumps(env)}\n"
    for name, table in ((f"retrieval_summary{tag}.csv", summary), (f"retrieval_pairs{tag}.csv", pr)):
        with (RESULTS / name).open("w") as f:
            f.write(note)
            table.to_csv(f, index=False)
    title = "149 boundary questions" if tag else "200 SQuAD questions"
    chart(summary, RESULTS / f"retrieval_chart{tag}.png", title)
    cols = ["retriever", "config", "answer_in_context", "aic_ci_low", "aic_ci_high",
            "gold_chunk_recall", "mean_tokens", "median_tokens", "mean_chunks", "aic_per_1k_tokens"]
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        for subset in ("all", "hard", "boundary", "low_overlap"):
            print(f"\n== {subset} ==")
            print(summary[summary.subset == subset][cols].to_string(index=False))
        print("\n== paired ==")
        print(pr[(pr.metric == "answer_in_context") & (pr.comparison == "B vs C")].drop(columns=["metric"]).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "boundary":
        main("boundary_questions.jsonl", "_boundary")
    else:
        main()
