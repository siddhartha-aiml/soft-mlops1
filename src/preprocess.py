"""Tweet text cleaning utilities used by both training and inference."""
from __future__ import annotations

import os
import re
import string
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

NLTK_DATA_DIR = os.environ.get(
    "NLTK_DATA",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "nltk_data"),
)
os.makedirs(NLTK_DATA_DIR, exist_ok=True)
if NLTK_DATA_DIR not in nltk.data.path:
    nltk.data.path.insert(0, NLTK_DATA_DIR)

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HTML_RE = re.compile(r"<.*?>")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
MULTISPACE_RE = re.compile(r"\s+")
PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def ensure_nltk_resources() -> None:
    for pkg, path in (
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
    ):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, download_dir=NLTK_DATA_DIR, quiet=True)


@lru_cache(maxsize=1)
def _stopwords() -> set[str]:
    ensure_nltk_resources()
    return set(stopwords.words("english"))


@lru_cache(maxsize=1)
def _lemmatizer() -> WordNetLemmatizer:
    ensure_nltk_resources()
    return WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Lowercase, strip urls/mentions/html/punct, lemmatize, drop stopwords."""
    if text is None:
        return ""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = text.replace("#", " ")
    text = text.translate(PUNCT_TABLE)
    text = NON_ALPHA_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()

    sw = _stopwords()
    lemm = _lemmatizer()
    tokens = [lemm.lemmatize(tok) for tok in text.split() if tok and tok not in sw and len(tok) > 1]
    return " ".join(tokens)
