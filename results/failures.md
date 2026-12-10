# Failure analysis

Cases read by hand. Retriever is hybrid unless stated. "In context" means the gold answer string is in the chunks given to the reader. A = top-5, B = top-5 + ±1 neighbours, C = top-k with B's token count, D = top-15.

## 1. Where C beats B: the answer chunk is ranked 6-15, but not next to a top-5 hit

This is the most common pattern on the main set (13 of 16 discordant questions in part (a) went to C).

**Q: "Who was the first European to travel the Amazon River?"** Gold: *Francisco de Orellana*

- The answer chunk (`a16_c008`) was ranked 10th. None of the top 5 came from the same part of the article, so B spent its extra ~900 tokens on neighbours of five unrelated chunks.
- C simply went down the ranking and reached rank 10.
- Reader: A `unknown`, B `unknown`, C `Francisco de Orellana`, D `Francisco de Orellana`.

**Q: "What is the primary purpose of chloroplasts?"** Gold: *to conduct photosynthesis*

- The answer chunk was the first chunk of the article (`a39_c000`), ranked 6th. The top 5 were other chloroplast chunks (`c010`, `c039`, `c005`, `c009`, `c052`), and none of them is next to `c000`.
- Answer in context: B no, C yes.

## 2. Where B beats C: the answer is next to a top hit

**Q: "Who gave a negative connotation to civil disobedience in recent history?"** Gold: *Vice President Agnew*

- Rank 1 was `a28_c005`. The answer is in the chunk just before it (`a28_c004`), which plain ranking put at 16.
- The top hit starts in the middle of a quote ("Like Alice in Wonderland, he often finds..."), and the earlier part of the quote with the answer is in the previous chunk. Expansion is built for this situation.

**Q: "What is the primary mission of the Daleks?"** Gold: *to "exterminate" all non-Dalek beings*

- The answer chunk (`a34_c048`) is not in the top 100 at all; the question shares no keywords with it.
- Its neighbour `a34_c049` (about Davros and the Master) was ranked 4th, so B pulled in the answer by luck of position.

## 3. Boundary set: the answer sentence is cut in two (BM25)

On the 149-question boundary set, B beats C with BM25 (15 questions vs 4). In 7 of those 15, C had the gold chunk but not the next one, so half the answer was missing:

| Question | End of the gold chunk | Start of the next chunk |
|---|---|---|
| What event was the worst example of Huguenot persecution? | "...The height of this persecution was the St." | "Bartholomew's Day massacre when 5,000 to 30,000 were killed..." |
| Who was Kennedy's vice president? | "...Kennedy sent a memo to Vice President Lyndon B." | "Johnson, asking Johnson to look into the status..." |
| What conditions must be met to prescribe a controlled substance? | "...by a licensed practitioner acting in the" | "course of legitimate doctor-patient relationship." |

The first two splits are caused by the chunker treating "St." and "B." as sentence ends. At least 17 of the 149 boundary questions look like this. The rest are real mid-sentence cuts (no sentence end in the 60-100 word window). Both kinds happen in real pipelines that use simple splitters.

## 4. Reader failures: the answer is in the context, but the 3B model misses it

When the answer was in the context, qwen2.5:3b gave an exact match only 41% (B) to 51% (D) of the time.

**Same answer sentence, different surrounding text, different result.**

- "How many households have kids under the age of 18?" Gold *68,511*. A, C and D answered correctly. B answered *158,349*, the total number of households from the same sentence. The answer sentence was in all four contexts; only the text around it differed.
- "Which monarchs was the Victoria and Albert Museum named after?" B said `unknown` although the answer was in its context. C answered *Queen Victoria and Prince Albert*.

**Long answers fail exact match.**

- "What did Luther not mean for the new mass to replace?" Gold *1523 adaptation of the Latin Mass*. B and D wrote a full sentence that paraphrases the context.
- F1 gives these partial credit. Exact match does not.

**Gold label problems (SQuAD noise).**

- "Who may be a spiritual teacher in the LDS Church?" Gold *many individuals*. All configs answered *a trusted friend*, because the passage says the role "may be filled by many individuals ..., often a trusted friend".
- "Which is one of the park features located in North Fresno?" Gold *Shinzen Japanese Gardens*. All configs said *Woodward Park*, the park that contains the gardens ("Woodward Park, which features the Shinzen Japanese Gardens, ... is in North Fresno").

## 5. Questions that cannot work in open retrieval

SQuAD questions were written while looking at one paragraph, so some depend on it:

- "For how long did Tesla receive this compensation?" (no config found the answer)
- "Who conducted this survey?" (only C found it, at rank 8, by luck)

Over a 2,909-chunk corpus, "this compensation" or "this survey" points nowhere. On the main set, 8 questions failed in every config; several are of this kind.
