from contexts import build_all, expand_neighbours, match_tokens
from metrics import answer_in_context, context_runs, exact_match, f1_score, mcnemar_exact


def _corpus():
    chunks = {}
    for art, n in ((0, 6), (1, 3)):
        for i in range(n):
            cid = f"a{art}_c{i}"
            chunks[cid] = {"chunk_id": cid, "article_id": art, "idx": i, "text": f"t{art}{i}", "n_tokens": 10 + i}
    neigh = {(c["article_id"], c["idx"]): cid for cid, c in chunks.items()}
    return chunks, neigh


def test_neighbours_added_in_document_order():
    chunks, neigh = _corpus()
    assert expand_neighbours(["a0_c3"], chunks, neigh, k=5) == ["a0_c2", "a0_c3", "a0_c4"]


def test_neighbours_respect_article_edges():
    chunks, neigh = _corpus()
    assert expand_neighbours(["a1_c0", "a0_c5"], chunks, neigh) == ["a1_c0", "a1_c1", "a0_c4", "a0_c5"]


def test_neighbours_deduplicated():
    chunks, neigh = _corpus()
    out = expand_neighbours(["a0_c2", "a0_c3"], chunks, neigh)
    assert out == ["a0_c1", "a0_c2", "a0_c3", "a0_c4"]
    assert len(out) == len(set(out))


def test_only_top_k_expanded():
    chunks, neigh = _corpus()
    out = expand_neighbours(["a0_c0", "a1_c1"], chunks, neigh, k=1)
    assert out == ["a0_c0", "a0_c1"]


def test_match_tokens_closest_prefix():
    tok = {"x": 100, "y": 100, "z": 100, "w": 100}
    assert match_tokens(["x", "y", "z", "w"], tok, 260) == ["x", "y", "z"]
    assert match_tokens(["x", "y", "z", "w"], tok, 240) == ["x", "y"]
    assert match_tokens(["x", "y", "z", "w"], tok, 250) == ["x", "y"]
    assert match_tokens(["x", "y", "z", "w"], tok, 400) == ["x", "y", "z", "w"]


def test_build_all_c_matches_b_per_question():
    chunks, neigh = _corpus()
    rank = ["a0_c3", "a1_c1", "a0_c0", "a0_c5", "a1_c2", "a0_c1", "a1_c0", "a0_c2", "a0_c4"]
    ctx = build_all(rank, rank, chunks, neigh)
    tok_b = sum(chunks[c]["n_tokens"] for c in ctx["B"])
    tok_c = sum(chunks[c]["n_tokens"] for c in ctx["C"])
    assert ctx["A"] == rank[:5]
    assert abs(tok_c - tok_b) <= max(chunks[c]["n_tokens"] for c in rank) / 2
    assert ctx["C"] == rank[: len(ctx["C"])]


def test_context_runs_merge_adjacent_only():
    chunks, _ = _corpus()
    runs = context_runs(["a0_c3", "a0_c1", "a0_c2", "a1_c0"], chunks)
    assert runs == ["t01 t02 t03", "t10"]


def test_answer_split_across_adjacent_chunks():
    chunks = {
        "a": {"article_id": 0, "idx": 0, "text": "built by Gustave"},
        "b": {"article_id": 0, "idx": 1, "text": "Eiffel in 1889"},
    }
    assert answer_in_context(["Gustave Eiffel"], ["a", "b"], chunks)
    assert not answer_in_context(["Gustave Eiffel"], ["a"], chunks)
    assert answer_in_context(["the Gustave"], ["a"], chunks)


def test_squad_em_f1():
    assert exact_match("The Eiffel Tower", ["Eiffel Tower"]) == 1.0
    assert exact_match("Eiffel", ["Eiffel Tower"]) == 0.0
    assert abs(f1_score("Eiffel", ["Eiffel Tower"]) - 2 / 3) < 1e-9
    assert f1_score("unknown", ["Paris"]) == 0.0


def test_mcnemar():
    r = mcnemar_exact([True, True, False, True], [True, False, False, False])
    assert (r["a_only"], r["b_only"]) == (2, 0)
    assert r["p_value"] == 0.5
