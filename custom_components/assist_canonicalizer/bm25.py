"""BM25 scoring for canonical utterance candidates."""

from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import log
from typing import Protocol

from .normalization import tokenize_normalized, tokenize_text


@dataclass(frozen=True, slots=True)
class BM25Document:
    """Tokenized BM25 document."""

    text: str
    tokens: tuple[str, ...]


class BM25DocumentLike(Protocol):
    """Document interface required by custom BM25 scoring."""

    @property
    def normalized_text(self) -> str:
        """Return normalized document text."""
        ...


@dataclass(frozen=True, slots=True)
class _PackedPostings:
    """Lossless storage for long posting lists, in original document order."""

    indices: array[int]
    contributions: array[float]


type _Postings = tuple[tuple[int, float], ...] | _PackedPostings


def _posting_pairs(postings: _Postings) -> Iterable[tuple[int, float]]:
    """Iterate compact or ordinary postings with the same scalar types."""
    if isinstance(postings, _PackedPostings):
        return zip(postings.indices, postings.contributions, strict=True)
    return postings


@lru_cache(maxsize=8192)
def _analyze_tokens(tokens: tuple[str, ...]) -> tuple[Counter[str], int]:
    """Compute term frequencies and length for a tokenized document."""
    return Counter(tokens), len(tokens)


@lru_cache(maxsize=8192)
def _analyze_document(text: str) -> tuple[tuple[str, ...], Counter[str], int]:
    """Tokenize and compute term frequencies and length for a document text."""
    tokens = tokenize_normalized(text)
    counter, length = _analyze_tokens(tokens)
    return tokens, counter, length


class BM25Index:
    """Small in-memory BM25 index for candidate ranking."""

    def __init__(self, documents: Sequence[BM25Document], k1: float = 1.5, b: float = 0.75) -> None:
        """Initialize a BM25 index from tokenized documents."""
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")
        documents = tuple(documents)
        self._size = len(documents)
        self._k1 = k1
        self._b = b
        token_count = sum(len(document.tokens) for document in documents)
        self._average_length = token_count / self._size if self._size else 0.0
        document_frequencies = self._build_document_frequencies(documents)
        self._inverse_document_frequencies = self._build_inverse_document_frequencies(
            document_frequencies
        )
        self._postings = self._build_postings(documents)
        n = self._size
        self._default_idf: float = log(1 + (n + 0.5) / 0.5) if n else 0.0

    @classmethod
    def from_texts(cls, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> BM25Index:
        """Build a BM25 index from raw text documents."""
        return cls(
            tuple(BM25Document(text=text, tokens=tokenize_text(text)) for text in texts), k1=k1, b=b
        )

    @classmethod
    def from_normalized_texts(
        cls, texts: Sequence[str], k1: float = 1.5, b: float = 0.75
    ) -> BM25Index:
        """Build a BM25 index from already-normalized text documents."""
        return cls(
            tuple(BM25Document(text=text, tokens=tokenize_normalized(text)) for text in texts),
            k1=k1,
            b=b,
        )

    @property
    def size(self) -> int:
        """Return the number of indexed documents."""
        return self._size

    def score(self, query: str) -> tuple[float, ...]:
        """Return normalized BM25 scores for every indexed document."""
        return self.score_tokens(tokenize_text(query))

    def score_tokens(self, query_tokens: tuple[str, ...]) -> tuple[float, ...]:
        """Return normalized BM25 scores for pre-tokenized query tokens."""
        doc_count = self._size
        if not query_tokens or not doc_count:
            return (0.0,) * doc_count
        raw_scores = self._score_documents(query_tokens)
        max_score = max(raw_scores, default=0.0)
        if max_score <= 0:
            return (0.0,) * doc_count
        inv_max = 1.0 / max_score
        return tuple(score * inv_max for score in raw_scores)

    @staticmethod
    def _build_document_frequencies(documents: Sequence[BM25Document]) -> dict[str, int]:
        """Build document frequency counts for indexed tokens."""
        frequencies: dict[str, int] = {}
        for document in documents:
            for token in set(document.tokens):
                frequencies[token] = frequencies.get(token, 0) + 1
        return frequencies

    def _build_inverse_document_frequencies(
        self, document_frequencies: dict[str, int]
    ) -> dict[str, float]:
        """Build BM25 inverse document frequency values by token."""
        document_count = self._size
        return {
            token: log(1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5))
            for token, document_frequency in document_frequencies.items()
        }

    def _build_postings(self, documents: Sequence[BM25Document]) -> dict[str, _Postings]:
        """Build posting lists with precomputed per-document score contributions."""
        postings = defaultdict(list)
        one_minus_b = 1.0 - self._b
        b_over_avg = self._b / self._average_length if self._average_length > 0 else 0.0
        idf_k1p1 = {
            token: idf * (self._k1 + 1) for token, idf in self._inverse_document_frequencies.items()
        }
        for document_index, document in enumerate(documents):
            len_factor = self._k1 * (one_minus_b + b_over_avg * len(document.tokens))
            for token, frequency in Counter(document.tokens).items():
                idf_mult = idf_k1p1[token]
                denominator = frequency + len_factor
                precomputed = (idf_mult * frequency) / denominator
                postings[token].append((document_index, precomputed))
        # Two array headers cost more than the savings on short lists. Keep
        # rare terms as tuples and use binary64 (Python float) for common terms.
        return {
            token: (
                _PackedPostings(
                    array("Q", (index for index, _ in values)),
                    array("d", (score for _, score in values)),
                )
                if len(values) >= 16
                else tuple(values)
            )
            for token, values in postings.items()
        }

    @staticmethod
    def _validate_bm25_params(k1: float, b: float) -> None:
        """Raise ValueError if k1 or b are out of the valid BM25 range."""
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

    def _score_documents(self, query_tokens: tuple[str, ...]) -> list[float]:
        """Return unnormalized BM25 scores using precomputed posting contributions."""
        if self._average_length == 0:
            return [0.0] * self._size
        raw_scores = [0.0] * self._size
        seen_tokens: set[str] = set()
        for token in query_tokens:
            if token in seen_tokens:
                continue
            seen_tokens.add(token)
            postings = self._postings.get(token)
            if postings is None:
                continue
            for document_index, precomputed_score in _posting_pairs(postings):
                raw_scores[document_index] += precomputed_score
        return raw_scores

    def raw_scores_sparse(self, query_tokens: tuple[str, ...]) -> dict[int, float]:
        """Return positive unnormalized BM25 scores keyed by touched document index."""
        if self._average_length == 0:
            return {}
        raw_scores: dict[int, float] = {}
        seen_tokens: set[str] = set()
        for token in query_tokens:
            if token in seen_tokens:
                continue
            seen_tokens.add(token)
            postings = self._postings.get(token)
            if postings is None:
                continue
            for document_index, precomputed_score in _posting_pairs(postings):
                raw_scores[document_index] = raw_scores.get(document_index, 0.0) + precomputed_score
        return raw_scores

    def score_custom_documents(
        self,
        query: str,
        documents: Sequence[str | BM25DocumentLike],
        k1: float | None = None,
        b: float | None = None,
    ) -> tuple[float, ...]:
        """Score custom normalized documents using this index for IDF/avg_length.

        Accepts either strings or Candidate-like objects. Caches tokenized tokens,
        Counters, and lengths to avoid repeated work in hot paths.
        """
        return self.score_custom_documents_tokens(tokenize_text(query), documents, k1=k1, b=b)

    def score_custom_documents_tokens(
        self,
        query_tokens: tuple[str, ...],
        documents: Sequence[str | BM25DocumentLike],
        k1: float | None = None,
        b: float | None = None,
    ) -> tuple[float, ...]:
        """Score custom documents using pre-tokenized query tokens."""
        use_k1 = k1 if k1 is not None else self._k1
        use_b = b if b is not None else self._b
        self._validate_bm25_params(use_k1, use_b)

        if not query_tokens or not documents:
            return tuple(0.0 for _ in documents)
        if self._average_length == 0:
            return tuple(0.0 for _ in documents)

        use_k1_plus_1 = use_k1 + 1
        weights = {
            token: self._inverse_document_frequencies.get(token, self._default_idf) * use_k1_plus_1
            for token in dict.fromkeys(query_tokens)
        }
        # For long free text, walk the short documents instead of probing every
        # query token per candidate. Accumulate in query order in both cases.
        token_order = {token: i for i, token in enumerate(weights)} if len(weights) > 32 else {}
        one_minus_b = 1.0 - use_b
        b_over_avg = use_b / self._average_length
        raw_scores: list[float] = []
        for doc in documents:
            if isinstance(doc, str):
                _, counter, length = _analyze_document(doc)
            elif (tokens := getattr(doc, "normalized_tokens", None)) is not None:
                counter, length = _analyze_tokens(tokens)
            else:
                _, counter, length = _analyze_document(doc.normalized_text)
            len_factor = use_k1 * (one_minus_b + b_over_avg * length)
            score = 0.0
            matching = (
                sorted(counter.keys() & token_order.keys(), key=token_order.__getitem__)
                if token_order and len(counter) < len(weights)
                else weights
            )
            for token in matching:
                if frequency := counter.get(token):
                    score += weights[token] * (frequency / (frequency + len_factor))
            raw_scores.append(score)

        max_score = max(raw_scores, default=0.0)
        if max_score <= 0:
            return tuple(0.0 for _ in raw_scores)
        return tuple(score / max_score for score in raw_scores)

    def raw_scores(self, query_tokens: tuple[str, ...]) -> list[float]:
        """Return raw unnormalized BM25 scores for all indexed documents."""
        return self._score_documents(query_tokens)

    def raw_score_tokens(
        self,
        doc_tokens: tuple[str, ...],
        query_tokens: tuple[str, ...],
    ) -> float:
        """Compute raw unnormalized BM25 score of custom doc_tokens against query_tokens."""
        if not query_tokens or not doc_tokens:
            return 0.0
        avg_len = self._average_length
        if avg_len == 0:
            return 0.0

        k1 = self._k1
        b = self._b
        k1_plus_1 = k1 + 1
        one_minus_b = 1.0 - b
        b_over_avg = b / avg_len

        counter = Counter(doc_tokens)
        length = len(doc_tokens)
        len_factor = k1 * (one_minus_b + b_over_avg * length)

        default_idf = self._default_idf

        raw_score = 0.0
        seen_tokens: set[str] = set()
        for token in query_tokens:
            if token in seen_tokens:
                continue
            seen_tokens.add(token)
            frequency = counter.get(token, 0)
            if frequency > 0:
                idf = self._inverse_document_frequencies.get(token, default_idf)
                raw_score += (idf * k1_plus_1 * frequency) / (frequency + len_factor)

        return raw_score


def clear_bm25_caches() -> None:
    """Clear all global LRU caches in BM25 module."""
    _analyze_tokens.cache_clear()
    _analyze_document.cache_clear()
