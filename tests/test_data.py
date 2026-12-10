from chunking import chunk_spans, sentence_spans
from common import normalize_answer
from data import build_articles, build_chunks, chunk_at, keyword_overlap


def _sentences(n_sent: int, words_per: int) -> str:
    return " ".join(" ".join(["w"] * (words_per - 1)) + " end." for _ in range(n_sent))


def test_chunks_cover_text_without_overlap():
    text = _sentences(20, 13)
    spans = chunk_spans(text, 100, 60)
    assert spans[0].start == 0 and spans[-1].end == len(text)
    for a, b in zip(spans, spans[1:]):
        assert a.end < b.start
        assert text[a.end : b.start].strip() == ""


def test_chunk_cuts_at_sentence_end():
    text = _sentences(20, 13)
    spans = chunk_spans(text, 100, 60)
    first = text[spans[0].start : spans[0].end]
    assert first.endswith("end.")
    assert len(first.split()) == 91


def test_chunk_cuts_mid_sentence_when_no_boundary():
    text = " ".join(["w"] * 250) + "."
    spans = chunk_spans(text, 100, 60)
    assert [len(text[s.start : s.end].split()) for s in spans] == [100, 100, 50]


def test_paragraph_break_is_sentence_end():
    text = "alpha beta gamma\n\ndelta epsilon"
    assert len(sentence_spans(text)) == 2


def test_gold_chunk_mapping_holds_answer_offset():
    import pandas as pd

    ctx1 = _sentences(10, 15) + " The capital is Paris."
    ctx2 = _sentences(10, 15)
    df = pd.DataFrame(
        {
            "title": ["T", "T"],
            "context": [ctx1, ctx2],
        }
    )
    arts = build_articles(df)
    assert arts[0]["text"].startswith(ctx1) and arts[0]["para_offsets"] == [0, len(ctx1) + 2]
    chunks = build_chunks(arts, 100, 60)
    by_art = {0: chunks}
    off = ctx1.index("Paris")
    c = chunk_at(by_art, 0, off)
    assert c["start"] <= off < c["end"]
    assert "Paris" in c["text"]
    off2 = arts[0]["para_offsets"][1] + 5
    assert chunk_at(by_art, 0, off2)["idx"] > c["idx"] or c["end"] > off2


def test_normalize_answer_squad_rule():
    assert normalize_answer("The  Eiffel-Tower!") == "eiffeltower"
    assert normalize_answer("an Apple") == "apple"


def test_keyword_overlap():
    assert keyword_overlap("Who built the Eiffel Tower?", "Gustave Eiffel built the tower") == 1.0
    assert keyword_overlap("Who built the Eiffel Tower?", "nothing here") == 0.0
