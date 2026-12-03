import pytest

from reviewsense_lite.hybrid import HybridSentimentClassifier, PurePythonTfidfClassifier

TRAIN_TEXTS = [
    "Battery life is amazing and display is crisp",
    "Superb build quality and fast charging",
    "Display brightness is impressive and clean UI",
    "Phone overheats quickly and battery drain is terrible",
    "Screen crashes and touch response is laggy",
    "Defective charging port and awful speaker",
    "Delivered on time with standard packaging",
    "Camera is okay for daylight and average sound",
]
TRAIN_LABELS = [
    "Positive",
    "Positive",
    "Positive",
    "Negative",
    "Negative",
    "Negative",
    "Neutral",
    "Neutral",
]


def test_pure_python_tfidf_classifier_fit_and_predict():
    clf = PurePythonTfidfClassifier().fit(TRAIN_TEXTS, TRAIN_LABELS)
    label, conf = clf.predict_one("amazing display and fast charging")
    assert label == "Positive"
    assert conf > 0.0


def test_pure_python_tfidf_validation():
    with pytest.raises(ValueError):
        PurePythonTfidfClassifier().fit([], [])
    with pytest.raises(RuntimeError):
        PurePythonTfidfClassifier().predict_one("hello")


def test_hybrid_classifier_lexicon_and_fitted_modes():
    clf = HybridSentimentClassifier(prefer_sklearn=False)
    unfitted = clf.predict("not good at all")
    assert unfitted["sentiment"] == "Negative"
    assert unfitted["backend"] == "lexicon-only"

    clf.fit(TRAIN_TEXTS, TRAIN_LABELS)
    preds = clf.predict_batch(["awesome battery life", "terrible overheating issue"])
    assert preds[0]["sentiment"] == "Positive"
    assert preds[1]["sentiment"] == "Negative"
    assert preds[0]["backend"] == "pure-python-tfidf"
