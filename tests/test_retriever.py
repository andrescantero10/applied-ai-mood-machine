from moodrag.knowledge_base import Example, GlossaryEntry, load_examples, load_glossary
from moodrag.retriever import Retriever


def test_knowledge_base_loads_with_valid_labels():
    examples = load_examples()
    assert len(examples) >= 40
    assert len(load_glossary()) > 20


def test_slang_post_retrieves_slang_neighbor():
    r = Retriever()
    ids = [x.example.id for x in r.similar_examples("this burger slaps")]
    assert "k23" in ids  # "this pizza slaps"


def test_stopwords_do_not_drive_similarity():
    r = Retriever()
    ids = [x.example.id for x in r.similar_examples("this playlist is goated")]
    assert "k04" not in ids  # "This is fine" shares only stopwords


def test_glossary_matches_phrases_and_emoji():
    r = Retriever()
    terms = {g.term for g in r.glossary_hits("Oh great, the song is fire no cap 🔥")}
    assert {"oh great", "fire", "no cap", "🔥"} <= terms


def test_glossary_matches_whole_words_only():
    r = Retriever()
    terms = {g.term for g in r.glossary_hits("the middle seat")}
    assert "mid" not in terms


def test_no_overlap_returns_no_examples():
    r = Retriever(examples=[Example("x1", "happy dog", "positive")], glossary=[])
    assert r.similar_examples("quarterly tax filing") == []


def test_results_are_ranked_and_capped():
    r = Retriever(k=2)
    results = r.similar_examples("I love getting stuck in traffic")
    assert len(results) == 2
    assert results[0].similarity >= results[1].similarity
    assert results[0].example.id == "k08"


def test_custom_glossary():
    r = Retriever(examples=[], glossary=[GlossaryEntry("yeet", "positive", "slang", "")])
    assert [g.term for g in r.glossary_hits("yeet!")] == ["yeet"]
