"""Context builders for configs A-E. C matches B's token count per question."""

from __future__ import annotations

from typing import Mapping, Sequence


def top_k(ranking: Sequence[str], k: int) -> list[str]:
    return list(ranking[:k])


def expand_neighbours(
    ranking: Sequence[str],
    chunks: Mapping[str, dict],
    neighbours: Mapping[tuple[int, int], str],
    k: int = 5,
    window: int = 1,
) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for cid in ranking[:k]:
        c = chunks[cid]
        group = []
        for d in range(-window, window + 1):
            nid = neighbours.get((c["article_id"], c["idx"] + d))
            if nid is not None:
                group.append(nid)
        for nid in group:
            if nid not in seen:
                seen.add(nid)
                out.append(nid)
    return out


def match_tokens(ranking: Sequence[str], n_tokens: Mapping[str, int], budget: int) -> list[str]:
    best_k, best_gap, total = 0, budget, 0
    for k, cid in enumerate(ranking, start=1):
        total += n_tokens[cid]
        gap = abs(total - budget)
        if gap < best_gap:
            best_k, best_gap = k, gap
        if total > budget:
            break
    return list(ranking[:best_k])


def context_tokens(ids: Sequence[str], n_tokens: Mapping[str, int]) -> int:
    return sum(n_tokens[i] for i in ids)


def build_all(
    rank100: Sequence[str],
    rank300: Sequence[str],
    chunks100: Mapping[str, dict],
    neighbours100: Mapping[tuple[int, int], str],
) -> dict[str, list[str]]:
    tok = {cid: c["n_tokens"] for cid, c in chunks100.items()}
    b = expand_neighbours(rank100, chunks100, neighbours100)
    return {
        "A": top_k(rank100, 5),
        "B": b,
        "C": match_tokens(rank100, tok, context_tokens(b, tok)),
        "D": top_k(rank100, 15),
        "E": top_k(rank300, 5),
    }
