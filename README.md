# Adjacent chunks vs more chunks in RAG

When a RAG system finds a good chunk, a common trick is to also add the chunk just before it and the chunk just after it ("±1 neighbour expansion"). This costs extra tokens. The same tokens could instead buy more top-ranked chunks.

This repo tests one question:

> At the same token budget, is it better to add ±1 neighbours to the top results, or to simply retrieve more chunks?

## Short answer

- **On normal questions, retrieving more chunks wins.** With the same number of tokens, plain top-k had the answer in context more often than ±1 expansion, with all three retrievers. The gap was significant with the hybrid retriever (0.925 vs 0.875, p = 0.021).
- **When the answer sentence is cut in two by chunking, expansion wins with BM25** (0.926 vs 0.852, p = 0.019). With dense and hybrid retrieval it was a tie.
- **Expansion is expensive.** Going from top-5 to top-5 + neighbours took context from about 585 to about 1,500 tokens (2.6x), for +2 to +5 points.
- **End to end with a small local model** (qwen2.5:3b, 50 questions), more chunks scored 0.46 exact match vs 0.36 for expansion. Same direction as above, but not significant at this sample size (p = 0.23).

My practical takeaway: do not turn on neighbour expansion by default. Spend the tokens on a deeper top-k, unless your chunker often cuts sentences in half. If it does, fix the chunker or use expansion.

## Background

The paper ["RMIT-ADM+S at TREC RAG 2026: Research Agents, Retriever Ablations, and Open-Weight Replication"](https://arxiv.org/abs/2611.16425) (arXiv 2611.16425) uses ±1 expansion on the top 5 results. In their 15-topic ablation, turning it off lowered the quality score (0-3 scale) by 0.067 with one writer model and 0.133 with another. There was no variance or significance test.

The paper does not compare expansion against simply retrieving more chunks with the same tokens, and it does not report the token cost of expansion on its own. This repo measures both, on a small public dataset that anyone can rerun on a laptop.

## Setup

**Data.** SQuAD v1.1 validation split (48 Wikipedia articles, 2,067 paragraphs). Each article is joined into one long document and split into chunks of about 100 words (2,909 chunks), cut at sentence ends when possible. Retrieval runs over all chunks of all articles together. Full details are in [`eval/dataset.md`](eval/dataset.md).

**Test sets.**

| Set | Size | What it is |
|---|---|---|
| Main | 200 | Random sample (seed 42) of questions whose answer appears in exactly one chunk of the corpus, so "the answer is in the context" can be checked exactly. |
| Boundary | 149 | Every eligible question whose answer sentence is split across two chunks. This is the case expansion is designed for. |
| Answer subset | 50 | Random subset of the main set (seed 42), used for the end-to-end test with a reader model. |

**Retrievers.** BM25 (`rank-bm25`), dense (`nomic-embed-text` through Ollama, cosine similarity), and hybrid (reciprocal rank fusion of the two, k = 60).

**Configs compared.**

| ID | Context given to the reader |
|---|---|
| A | Top 5 chunks |
| B | Top 5 chunks + the previous and next chunk of each (the paper's method), duplicates removed |
| C | Top k chunks, with k picked per question so the token count matches B's for that question |
| D | Top 15 chunks |
| E | Top 5 chunks from a second index with 3x larger chunks (~300 words) |

B vs C is the key comparison: same question, same token count, different way of spending the tokens.

**Metrics.**

- *Answer in context*: a gold answer appears in the retrieved text after SQuAD normalisation (lowercase, no punctuation, no articles). Adjacent chunks are joined first, so an answer split across two chunks counts only if both are present.
- *Tokens*: counted with tiktoken `cl100k_base`.
- *Reader answers*: SQuAD exact match (EM) and token F1.
- *Statistics*: 95% bootstrap intervals (1,000 resamples, seed 42) and an exact McNemar test for paired comparisons.

**Hardware.** Intel i7-1185G7 laptop CPU (8 threads), 30.7 GB RAM, Linux, Python 3.11, Ollama 0.18.2. No GPU and no paid APIs. Exact versions and model digests are in [`results/environment.json`](results/environment.json).

## Results

### Main set (200 questions): is the answer in the context?

| Config | BM25 | Dense | Hybrid | Mean tokens |
|---|---|---|---|---|
| A: top-5 | 0.870 | 0.665 | 0.840 | ~585 |
| B: top-5 + ±1 neighbours | 0.895 | 0.710 | 0.875 | ~1,500 |
| C: top-k, same tokens as B | **0.920** | **0.750** | **0.925** | ~1,500 |
| D: top-15 | 0.925 | 0.760 | 0.935 | ~1,740 |
| E: top-5, 3x larger chunks | 0.900 | 0.590 | 0.800 | ~1,870 |

B vs C, paired on the same questions:

| Retriever | B minus C (95% CI) | Only B found it | Only C found it | McNemar p |
|---|---|---|---|---|
| BM25 | -0.025 (-0.055 to 0.005) | 3 | 8 | 0.23 |
| Dense | -0.040 (-0.075 to -0.010) | 3 | 11 | 0.057 |
| Hybrid | -0.050 (-0.095 to -0.010) | 3 | 13 | 0.021 |

![Answer-in-context vs tokens, main set](results/retrieval_chart.png)

### Boundary set (149 questions): the answer sentence is cut by chunking

| Config | BM25 | Dense | Hybrid |
|---|---|---|---|
| A: top-5 | 0.805 | 0.577 | 0.725 |
| B: top-5 + ±1 neighbours | **0.926** | 0.685 | 0.832 |
| C: top-k, same tokens as B | 0.852 | 0.664 | 0.826 |
| D: top-15 | 0.852 | 0.678 | 0.839 |
| E: top-5, 3x larger chunks | 0.933 | 0.624 | 0.779 |

B vs C: BM25 +0.074 (CI 0.020 to 0.128, 15 vs 4 questions, p = 0.019). Dense +0.020 (p = 0.65). Hybrid +0.007 (p = 1.0).

![Answer-in-context vs tokens, boundary set](results/retrieval_chart_boundary.png)

### End to end (50 questions, hybrid retriever, qwen2.5:3b reader)

| Config | Exact match (95% CI) | F1 | Answered "unknown" | Mean prompt tokens |
|---|---|---|---|---|
| A: top-5 | 0.38 (0.26-0.52) | 0.54 | 26% | 690 |
| B: top-5 + ±1 neighbours | 0.36 (0.22-0.50) | 0.52 | 24% | 1,672 |
| C: top-k, same tokens as B | 0.46 (0.32-0.60) | 0.59 | 20% | 1,677 |
| D: top-15 | 0.48 (0.34-0.60) | 0.63 | 18% | 1,895 |

B vs C exact match: 3 questions only B got right, 8 only C got right, p = 0.23 (not significant). The reader ran at temperature 0 and took about 28 s for A and 77 s for B or C per question on CPU. D's latency is not comparable, because its prompt begins with C's prompt and Ollama reused the cache.

## What the results mean

1. **Why more chunks usually wins.** Expansion only helps if the answer sits right next to a top-5 hit. More often, the answer chunk was ranked 6-15 and came from a different part of the article. Plain top-k reaches it; expansion spends its tokens on neighbours that do not contain it.
2. **Why expansion wins on the boundary set with BM25.** BM25 finds the half of the sentence that shares the question's words, and the other half (with the answer) is in the next chunk. Expansion adds exactly that chunk. Dense and hybrid retrieval often found both halves anyway, so the gap closed.
3. **Bigger chunks are a different fix.** 3x larger chunks did well with BM25, especially on the boundary set (0.933), but hurt dense retrieval (0.590 on the main set). Long chunks seem to blur the embedding.
4. **The small reader is the bottleneck.** Even when the answer was in the context, qwen2.5:3b got an exact match only 41-51% of the time. Retrieval numbers (parts above) do not depend on the reader and are the more reliable result here.

## Failures

Read by hand in [`results/failures.md`](results/failures.md). The main patterns:

- C wins when the answer chunk is ranked 6-15 but is not next to any top-5 hit (13 of 16 split decisions on the main set, hybrid).
- B wins when the top hit starts mid-quote or mid-sentence and the answer is in the chunk before or after it.
- Some boundary splits come from the simple sentence splitter treating "St." or "Lyndon B." as a sentence end (at least 17 of 149).
- Some SQuAD questions only make sense next to their paragraph ("Who conducted this survey?"), so they fail in open retrieval.
- A few gold labels are arguable (for example "many individuals" vs the model's "a trusted friend", both supported by the passage).

## Limits

- SQuAD is short, clean Wikipedia text with mostly one-sentence answers. Long technical documents, tables or multi-hop questions may behave differently. Expansion may help more when answers span several sentences.
- The question filter keeps only answers that appear once in the corpus. This removes many short answers (years, numbers), so the set leans towards longer and rarer answers.
- On SQuAD, BM25 beat dense retrieval. This is known for this dataset (questions reuse words from the paragraph). Results with a stronger embedding model may differ.
- One chunk size (~100 words) and one expansion width (±1) were tested.
- The end-to-end test used 50 questions and one small model on CPU. It is enough to see a direction, not to prove a difference.
- Answer-in-context checks string presence, not whether the reader can use the context.

## How to reproduce

You need Python 3.11, `make` and [Ollama](https://ollama.com) running locally.

```bash
make setup   # venv, pinned packages, pull nomic-embed-text and qwen2.5:3b
make run     # download SQuAD, chunk, build test sets, embed and rank (~30 min on CPU)
make eval    # retrieval metrics and charts for the main and boundary sets
```

Optional:

```bash
make answers # end-to-end reader test, ~3 hours on CPU, resumes if stopped
make test    # unit tests for chunking, context building and scoring
```

## Repo layout

```
src/
  chunking.py        sentence-aware word chunker
  data.py            download SQuAD, build chunks and test sets
  retrieve.py        BM25, dense and hybrid rankings
  contexts.py        configs A-E
  metrics.py         answer-in-context, EM/F1, bootstrap, McNemar
  eval_retrieval.py  retrieval results and charts
  eval_answers.py    end-to-end reader test
eval/                test sets and dataset notes
results/             summaries, per-question results, charts, failure notes
tests/               pytest tests
```

## Related work

- The paper above: [arXiv 2611.16425](https://arxiv.org/abs/2611.16425), code at [rmit-ir/trec-rag-26](https://github.com/rmit-ir/trec-rag-26).
- [AkashB98/rag-writer-chunk-ablation-kit](https://github.com/AkashB98/rag-writer-chunk-ablation-kit): a synthetic ablation inspired by the same paper. It found that expansion helps a lot when facts are planted across adjacent chunks and very little under lexical mismatch. It does not include a same-token top-k control.

## Licence

Code: MIT (see `LICENSE`). Data: SQuAD v1.1 (Rajpurkar et al., 2016) is released under CC BY-SA 4.0; the files in `eval/` contain questions and answers from it.
