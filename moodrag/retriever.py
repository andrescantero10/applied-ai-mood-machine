"""
Retrieval step: find the labeled posts and glossary notes relevant to an input.

Similar posts are ranked with TF-IDF cosine similarity over the same tokens
the original MoodAnalyzer produces (so emoji count as words). Glossary terms
are matched as whole words or whole phrases.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from mood_analyzer import MoodAnalyzer
from moodrag.knowledge_base import Example, GlossaryEntry, load_examples, load_glossary

# Function words carry no mood and otherwise dominate similarity on short posts
# ("this is fine" vs "this playlist is goated"). Negators and "but" are kept on
# purpose because they change meaning.
STOPWORDS = {
    "a", "an", "the", "this", "that", "these", "those", "is", "am", "are", "was",
    "were", "be", "been", "i", "i'm", "im", "me", "my", "you", "your", "it", "it's",
    "we", "our", "they", "he", "she", "her", "his", "to", "of", "in", "on", "at",
    "for", "with", "and", "or", "so", "just", "then", "after", "before", "about",
    "again", "today", "right",
}


@dataclass(frozen=True)
class RetrievedExample:
    example: Example
    similarity: float


@dataclass(frozen=True)
class RetrievalResult:
    examples: List[RetrievedExample]
    glossary: List[GlossaryEntry]

    @property
    def top_similarity(self) -> float:
        return self.examples[0].similarity if self.examples else 0.0

    def evidence_ids(self) -> List[str]:
        return [r.example.id for r in self.examples]


class Retriever:
    def __init__(
        self,
        examples: Optional[Sequence[Example]] = None,
        glossary: Optional[Sequence[GlossaryEntry]] = None,
        k: int = 4,
        min_similarity: float = 0.05,
    ) -> None:
        self.examples = list(examples) if examples is not None else load_examples()
        self.glossary = list(glossary) if glossary is not None else load_glossary()
        self.k = k
        self.min_similarity = min_similarity
        self._tokenizer = MoodAnalyzer()
        self._doc_vectors = []
        self._idf: Dict[str, float] = {}
        self._build_index()

    def tokenize(self, text: str) -> List[str]:
        return self._tokenizer.preprocess(text)

    def content_tokens(self, text: str) -> List[str]:
        return [t for t in self.tokenize(text) if t not in STOPWORDS]

    def _build_index(self) -> None:
        docs = [Counter(self.content_tokens(ex.text)) for ex in self.examples]
        n = len(docs)
        df = Counter(term for doc in docs for term in doc)
        # Smoothed IDF so a term in every document still counts a little.
        self._idf = {term: math.log((1 + n) / (1 + count)) + 1 for term, count in df.items()}
        self._doc_vectors = [self._vectorize(doc) for doc in docs]

    def _vectorize(self, counts: Counter) -> Dict[str, float]:
        vec = {t: c * self._idf.get(t, 0.0) for t, c in counts.items() if t in self._idf}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {t: v / norm for t, v in vec.items()} if norm else {}

    def similar_examples(self, text: str) -> List[RetrievedExample]:
        query = self._vectorize(Counter(self.content_tokens(text)))
        if not query:
            return []
        scored = []
        for ex, doc in zip(self.examples, self._doc_vectors):
            sim = sum(w * doc.get(t, 0.0) for t, w in query.items())
            if sim >= self.min_similarity:
                scored.append(RetrievedExample(ex, round(sim, 3)))
        scored.sort(key=lambda r: r.similarity, reverse=True)
        return scored[: self.k]

    def glossary_hits(self, text: str) -> List[GlossaryEntry]:
        normalized = " ".join(self.tokenize(text))
        lowered = text.lower()
        hits = []
        for entry in self.glossary:
            if not re.search(r"\w", entry.term) or "," in entry.term:
                # Emoji, symbols, and phrases with punctuation: plain substring.
                found = entry.term in lowered
            else:
                found = re.search(rf"(?<!\S){re.escape(entry.term)}(?!\S)", normalized) is not None
            if found:
                hits.append(entry)
        return hits

    def retrieve(self, text: str) -> RetrievalResult:
        return RetrievalResult(self.similar_examples(text), self.glossary_hits(text))
