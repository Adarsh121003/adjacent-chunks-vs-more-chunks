"""Download SQuAD v1.1 validation, chunk one document per article, build the test sets."""

from __future__ import annotations

import bisect
import random
import sys
from pathlib import Path
from collections import defaultdict

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir

from chunking import chunk_spans, sentence_spans
from common import DATA, EVAL, SEED, count_tokens, normalize_answer, word_tokens, write_jsonl

SQUAD_URL = (
    "https://huggingface.co/datasets/rajpurkar/squad/resolve/main/"
    "plain_text/validation-00000-of-00001.parquet"
)
SQUAD_FILE = DATA / "squad_v1.1_validation.parquet"
N_QUESTIONS = 200
N_ANSWER_SUBSET = 50
LOW_OVERLAP = 0.5
CHUNK_SIZES = {100: (100, 60), 300: (300, 180)}


def download() -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    if not SQUAD_FILE.exists():
        r = requests.get(SQUAD_URL, timeout=120)
        r.raise_for_status()
        SQUAD_FILE.write_bytes(r.content)
    return pd.read_parquet(SQUAD_FILE)


def build_articles(df: pd.DataFrame) -> list[dict]:
    articles: dict[str, dict] = {}
    for row in df.itertuples(index=False):
        art = articles.setdefault(row.title, {"title": row.title, "paragraphs": [], "index": {}})
        if row.context not in art["index"]:
            art["index"][row.context] = len(art["paragraphs"])
            art["paragraphs"].append(row.context)
    out = []
    for a_i, art in enumerate(articles.values()):
        offsets, pos = [], 0
        for p in art["paragraphs"]:
            offsets.append(pos)
            pos += len(p) + 2
        out.append(
            {
                "article_id": a_i,
                "title": art["title"],
                "text": "\n\n".join(art["paragraphs"]),
                "para_offsets": offsets,
                "para_index": art["index"],
            }
        )
    return out


def build_chunks(articles: list[dict], max_words: int, min_words: int) -> list[dict]:
    chunks = []
    for art in articles:
        for idx, sp in enumerate(chunk_spans(art["text"], max_words, min_words)):
            text = art["text"][sp.start : sp.end]
            chunks.append(
                {
                    "chunk_id": f"a{art['article_id']:02d}_c{idx:03d}",
                    "article_id": art["article_id"],
                    "idx": idx,
                    "start": sp.start,
                    "end": sp.end,
                    "n_words": len(text.split()),
                    "n_tokens": count_tokens(text),
                    "text": text,
                }
            )
    return chunks


def chunk_at(chunks_by_art: dict[int, list[dict]], article_id: int, offset: int) -> dict:
    arts = chunks_by_art[article_id]
    starts = [c["start"] for c in arts]
    i = bisect.bisect_right(starts, offset) - 1
    if i >= 0 and offset < arts[i]["end"]:
        return arts[i]
    return arts[min(i + 1, len(arts) - 1)]


def keyword_overlap(question: str, chunk_text: str) -> float:
    q = set(word_tokens(question))
    if not q:
        return 1.0
    return len(q & set(word_tokens(chunk_text))) / len(q)


def main() -> None:
    df = download()
    articles = build_articles(df)
    corpora = {}
    for name, (mx, mn) in CHUNK_SIZES.items():
        chunks = build_chunks(articles, mx, mn)
        write_jsonl(DATA / f"chunks_{name}.jsonl", chunks)
        by_art = defaultdict(list)
        for c in chunks:
            by_art[c["article_id"]].append(c)
        corpora[name] = (chunks, by_art)
        print(f"chunks_{name}: {len(chunks)} chunks, "
              f"mean {sum(c['n_words'] for c in chunks) / len(chunks):.1f} words")

    chunks100, by_art100 = corpora[100]
    _, by_art300 = corpora[300]
    norm_chunks = [normalize_answer(c["text"]) for c in chunks100]
    art_by_title = {a["title"]: a for a in articles}

    candidates, skipped = [], defaultdict(int)
    for row in df.itertuples(index=False):
        art = art_by_title[row.title]
        p_off = art["para_offsets"][art["para_index"][row.context]]
        golds = [str(t) for t in row.answers["text"]]
        start = p_off + int(row.answers["answer_start"][0])
        end = start + len(golds[0])
        norm_golds = [g for g in {normalize_answer(g) for g in golds} if g]
        if not norm_golds:
            skipped["empty_answer"] += 1
            continue
        # Keep only questions whose answer appears in at most one chunk of the whole corpus.
        hits = {i for i, t in enumerate(norm_chunks) for g in norm_golds if g in t}
        if len(hits) > 1:
            skipped["answer_in_multiple_chunks"] += 1
            continue
        gold = chunk_at(by_art100, art["article_id"], start)
        gold_end = chunk_at(by_art100, art["article_id"], max(end - 1, start))
        gold300 = chunk_at(by_art300, art["article_id"], start)
        sent = next((s for s in sentence_spans(art["text"]) if s.start <= start < s.end), None)
        sent_split = sent is not None and not (gold["start"] <= sent.start and sent.end <= gold["end"])
        overlap = keyword_overlap(row.question, gold["text"])
        candidates.append(
            {
                "id": row.id,
                "question": row.question,
                "answers": golds,
                "article_id": art["article_id"],
                "title": row.title,
                "answer_start": start,
                "gold_chunk": gold["chunk_id"],
                "gold_chunk_300": gold300["chunk_id"],
                "answer_spans_chunks": gold_end["chunk_id"] != gold["chunk_id"],
                "answer_sentence_split": sent_split,
                "keyword_overlap": round(overlap, 3),
                "low_overlap": overlap < LOW_OVERLAP,
            }
        )
    for q in candidates:
        q["hard"] = q["answer_sentence_split"] or q["answer_spans_chunks"] or q["low_overlap"]

    rng = random.Random(SEED)
    sample = rng.sample(candidates, N_QUESTIONS)
    sub_ids = set(q["id"] for q in random.Random(SEED).sample(sample, N_ANSWER_SUBSET))
    for q in sample:
        q["in_answer_subset"] = q["id"] in sub_ids
    write_jsonl(EVAL / "questions.jsonl", sample)
    boundary = [dict(q, in_answer_subset=False) for q in candidates
                if q["answer_sentence_split"] or q["answer_spans_chunks"]]
    write_jsonl(EVAL / "boundary_questions.jsonl", boundary)
    print(f"boundary set: {len(boundary)} questions")

    print(f"articles: {len(articles)}, paragraphs: {sum(len(a['para_offsets']) for a in articles)}")
    print(f"questions total: {len(df)}, eligible: {len(candidates)}, skipped: {dict(skipped)}")
    print(f"sampled: {len(sample)}, hard: {sum(q['hard'] for q in sample)} "
          f"(sentence split {sum(q['answer_sentence_split'] for q in sample)}, "
          f"answer spans chunks {sum(q['answer_spans_chunks'] for q in sample)}, "
          f"low overlap {sum(q['low_overlap'] for q in sample)})")


if __name__ == "__main__":
    main()
