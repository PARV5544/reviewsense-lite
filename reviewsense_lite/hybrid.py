"""Extensible TF-IDF (1,2)-gram + Logistic Regression hybrid classifier slot.

Designed per Sections 3.2 and 8.2 of the ReviewSense Lite architecture:
- Uses scikit-learn TfidfVectorizer(ngram_range=(1, 2)) + LogisticRegression when
  the optional [ml] dependency is installed.
- Falls back cleanly to a pure-Python TF-IDF (1,2)-gram cosine-centroid classifier
  so all workflows remain functional under zero-dependency CPU environments.
"""

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from reviewsense_lite.engine import analyze_review_sentiment, clean_tokenize

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover - tested via pure-Python fallback path
    HAS_SKLEARN = False


def _extract_ngrams(text: str) -> List[str]:
    tokens = clean_tokenize(text)
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


class PurePythonTfidfClassifier:
    """Zero-dependency sparse TF-IDF (1,2)-gram centroid classifier."""

    def __init__(self) -> None:
        self.idf: Dict[str, float] = {}
        self.centroids: Dict[str, Dict[str, float]] = {}
        self.classes_: List[str] = []

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "PurePythonTfidfClassifier":
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must be non-empty and of equal length.")

        doc_freq: Counter = Counter()
        tokenized_docs = [_extract_ngrams(t) for t in texts]
        for doc in tokenized_docs:
            doc_freq.update(set(doc))

        n_docs = len(tokenized_docs)
        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in doc_freq.items()
        }

        class_sums: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        class_counts: Counter = Counter()

        for doc, label in zip(tokenized_docs, labels):
            vec = self._vectorize(doc)
            class_counts[label] += 1
            for term, val in vec.items():
                class_sums[label][term] += val

        self.classes_ = sorted(class_counts.keys())
        self.centroids = {}
        for label in self.classes_:
            count = class_counts[label]
            raw_centroid = {term: total / count for term, total in class_sums[label].items()}
            self.centroids[label] = self._l2_normalize(raw_centroid)
        return self

    def _vectorize(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        vec = {term: float(cnt) * self.idf[term] for term, cnt in tf.items() if term in self.idf}
        return self._l2_normalize(vec)

    @staticmethod
    def _l2_normalize(vec: Dict[str, float]) -> Dict[str, float]:
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0.0:
            return {}
        return {k: v / norm for k, v in vec.items()}

    def predict_one(self, text: str) -> Tuple[str, float]:
        if not self.centroids:
            raise RuntimeError("Classifier must be fitted before calling predict_one.")
        vec = self._vectorize(_extract_ngrams(text))
        best_label = "Neutral"
        best_sim = -1.0
        for label, centroid in self.centroids.items():
            sim = sum(val * centroid.get(term, 0.0) for term, val in vec.items())
            if sim > best_sim:
                best_sim = sim
                best_label = label
        return best_label, round(max(0.0, best_sim), 4)


class HybridSentimentClassifier:
    """Combines negation-aware lexical scoring with TF-IDF (1,2)-gram classification."""

    def __init__(self, lexicon_weight: float = 0.65, prefer_sklearn: bool = True) -> None:
        self.lexicon_weight = lexicon_weight
        self.prefer_sklearn = prefer_sklearn and HAS_SKLEARN
        self._vectorizer: Optional[object] = None
        self._logreg: Optional[object] = None
        self._fallback: Optional[PurePythonTfidfClassifier] = None
        self.is_fitted = False

    @property
    def backend_name(self) -> str:
        if self.prefer_sklearn:
            return "sklearn-tfidf-logreg"
        return "pure-python-tfidf"

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "HybridSentimentClassifier":
        if self.prefer_sklearn:
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            features = self._vectorizer.fit_transform(texts)
            self._logreg = LogisticRegression(max_iter=500, C=1.0)
            self._logreg.fit(features, labels)
        else:
            self._fallback = PurePythonTfidfClassifier().fit(texts, labels)
        self.is_fitted = True
        return self

    def predict(self, text: str) -> Dict[str, object]:
        lex_label, lex_score, _ = analyze_review_sentiment(text)
        if not self.is_fitted:
            return {
                "sentiment": lex_label,
                "lexicon_score": lex_score,
                "ml_label": None,
                "ml_confidence": None,
                "backend": "lexicon-only",
            }

        if self.prefer_sklearn and self._vectorizer is not None and self._logreg is not None:
            vec = self._vectorizer.transform([text])
            probs = self._logreg.predict_proba(vec)[0]
            classes = list(self._logreg.classes_)
            best_idx = max(range(len(classes)), key=lambda idx: probs[idx])
            ml_label = str(classes[best_idx])
            ml_conf = round(float(probs[best_idx]), 4)
        else:
            assert self._fallback is not None
            ml_label, ml_conf = self._fallback.predict_one(text)

        # Blend: strong lexical negation signal takes precedence when decisive
        final_label = lex_label if abs(lex_score) >= 0.6 else ml_label
        return {
            "sentiment": final_label,
            "lexicon_score": lex_score,
            "ml_label": ml_label,
            "ml_confidence": ml_conf,
            "backend": self.backend_name,
        }

    def predict_batch(self, texts: Iterable[str]) -> List[Dict[str, object]]:
        return [self.predict(t) for t in texts]
