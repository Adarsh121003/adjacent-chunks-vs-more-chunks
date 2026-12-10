# Test set

Built by `src/data.py` (run `make data`). File: `eval/questions.jsonl`.

## Source

SQuAD v1.1 validation split (Rajpurkar et al., 2016), CC BY-SA 4.0, downloaded from the Hugging Face dataset `rajpurkar/squad` (`plain_text/validation-00000-of-00001.parquet`). It has 10,570 questions over 2,067 paragraphs from 48 Wikipedia articles.

## Corpus

- One document per article: its paragraphs joined by a blank line, in original order.
- `data/chunks_100.jsonl`: 2,909 chunks, mean 87.2 words and 114.8 tokens (tiktoken `cl100k_base`). Used by configs A-D.
- `data/chunks_300.jsonl`: 912 chunks, mean 278.3 words. Used by config E.
- Chunking rule: close a chunk at 100 words (300 for E), then cut back to the last sentence end if that keeps at least 60 words (180 for E); otherwise cut mid-sentence. No overlap. A sentence end is a word ending in `.`, `!` or `?`, or the end of a paragraph. Chunks can cross paragraph borders inside an article.
- Retrieval is over the whole corpus (all 48 articles), not one article.

## Question filter

A question is kept only if none of its normalised gold answers (SQuAD rule: lowercase, no punctuation, no articles) appears in more than one 100-word chunk of the **whole corpus**. This keeps "answer in context" honest: a retrieved chunk from another place cannot match by accident. It removes 5,789 of 10,570 questions (4,781 eligible).

Side effect: short, common answers (years, numbers, single common words) are removed more often, so the test set leans towards longer and rarer answers (mean 3.9 words in the first gold answer).

## Sample

- 200 questions, `random.Random(42).sample` over the eligible list, from 46 of the 48 articles.
- `in_answer_subset`: 50 of the 200 (again seed 42), used for part (b) end-to-end answers.

## Fields

| Field | Meaning |
|---|---|
| `id`, `question`, `answers`, `title`, `article_id` | From SQuAD |
| `answer_start` | Character offset of the first gold answer inside the article document |
| `gold_chunk` / `gold_chunk_300` | Chunk holding `answer_start` in the 100 / 300-word corpus |
| `answer_spans_chunks` | The answer text itself crosses a chunk border |
| `answer_sentence_split` | The sentence holding the answer is split across two chunks |
| `keyword_overlap` | Share of the question's non-stopword words found in the gold chunk |
| `low_overlap` | `keyword_overlap < 0.5` |
| `hard` | Any of the three flags above |

## Hard subset

47 of 200 questions are `hard`: 42 low keyword overlap, 5 with the answer sentence split across chunks, 0 with the answer itself crossing a border. The subset is small, so its confidence intervals are wide. 12 hard questions are in the 50-question answer subset.

## Boundary set

`eval/boundary_questions.jsonl`: every eligible question (all 4,781, not a sample) whose answer sentence is split across two 100-word chunks, or whose answer crosses a chunk border. 149 questions; 5 of them are also in the main 200. This is the case ±1 expansion is designed for, so it is scored separately with `python -I src/eval_retrieval.py boundary`.
