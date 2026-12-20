"""Lightweight, transparent review analytics without external API calls.

Sentiment: TextBlob Pattern polarity (lexicon/rule-based, NOT an LLM).
Theme tagging: auditable keyword rules.
Topic discovery: scikit-learn TF-IDF + non-negative matrix factorisation (ML).
"""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from textblob import TextBlob

# Theme rules are intentionally readable and editable for a beginner.
THEME_TERMS: dict[str, tuple[str, ...]] = {
    "Delivery": (
        r"\bdeliver(?:y|ed|ies)?\b", r"\bshipp?ing\b", r"\barriv(?:e|ed|al)\b",
        r"\bcourier\b", r"\bdispatch(?:ed)?\b", r"\blate\b", r"\bfast\b",
        r"\bdelayed?\b", r"\btracking\b",
    ),
    "Quality & durability": (
        r"\bquality\b", r"\bbroke(?:n)?\b", r"\bflimsy\b", r"\bsturdy\b",
        r"\bdurab(?:le|ility)\b", r"\bmaterial\b", r"\bdefect(?:ive)?\b",
        r"\bfaulty\b", r"\bfinish\b", r"\bsolid\b", r"\bcheaply made\b",
        r"\bwell.made\b", r"\bfall(?:ing)? apart\b",
    ),
    "Packaging": (
        r"\bpackag(?:e|ed|ing)\b", r"\bbox(?:es)?\b", r"\bwrapped\b",
        r"\bprotective\b", r"\bbubble wrap\b", r"\bcrushed\b", r"\bparcel\b",
    ),
    "Price & value": (
        r"\bprice\b", r"\bvalue\b", r"\bexpensive\b", r"\baffordable\b",
        r"\boverpriced\b", r"\bbargain\b", r"\bcost\b", r"\bworth\b",
        r"\bdiscount\b", r"\bcheap\b",
    ),
    "Size & fit": (
        r"\bsiz(?:e|ing|ed)\b", r"\bfit(?:s|ted|ting)?\b", r"\btoo small\b",
        r"\btoo large\b", r"\bdimension(?:s)?\b", r"\bmeasurement(?:s)?\b",
        r"\bwidth\b", r"\blength\b", r"\broomy\b",
    ),
    "Assembly & instructions": (
        r"\bassembl(?:e|y|ing|ed)\b", r"\binstruction(?:s)?\b", r"\bmanual\b",
        r"\bput together\b", r"\bbuild(?:ing)?\b", r"\btool(?:s)?\b",
        r"\bscrews?\b", r"\binstall(?:ation|ed|ing)?\b",
    ),
    "Customer service": (
        r"\bcustomer service\b", r"\bsupport team\b", r"\bhelpdesk\b",
        r"\bagent\b", r"\bcontact(?:ed)?\b", r"\bhelpline\b", r"\bphone\b",
        r"\brepl(?:y|ied)\b", r"\bresponse\b",
    ),
    "Returns & refunds": (
        r"\breturn(?:ed|s|ing)?\b", r"\brefund(?:ed|s)?\b", r"\breplacement\b",
        r"\bexchange(?:d)?\b", r"\bmoney back\b", r"\bsend it back\b",
    ),
    "Stock & availability": (
        r"\bin stock\b", r"\bout of stock\b", r"\bavailability\b",
        r"\bavailable\b", r"\bback.?order\b", r"\brestock\b",
        r"\bclick and collect\b", r"\bcollection\b",
    ),
    "Checkout & app": (
        r"\bapp\b", r"\bwebsite\b", r"\bcheckout\b", r"\bbasket\b",
        r"\bpayment\b", r"\blogin\b", r"\blog.in\b", r"\bcart\b",
        r"\bonline order\b", r"\bcrash(?:ed|es)?\b",
    ),
    "Appearance & design": (
        r"\bcolour\b", r"\bcolor\b", r"\blook(?:s|ed)?\b", r"\bdesign\b",
        r"\bstylish\b", r"\bpattern\b", r"\baesthetic\b", r"\bphoto(?:s)?\b",
        r"\bpicture(?:s)?\b", r"\bbeautiful\b",
    ),
}

COMPILED_THEMES = {
    theme: tuple(re.compile(pattern, flags=re.IGNORECASE) for pattern in patterns)
    for theme, patterns in THEME_TERMS.items()
}

TOPIC_STOPWORDS = [
    "product", "item", "bought", "ordered", "buy", "purchase", "really", "very",
    "much", "one", "also", "would", "could", "just", "got", "get", "still",
    "overall", "thing", "things", "use", "used", "using", "quite", "seems",
    "make", "made", "well", "like", "little", "lot", "great", "good", "bad",
    "excellent", "nice", "poor", "perfect", "amazing", "happy", "disappointed",
]


def sentiment_label(score: float, positive_cutoff: float = 0.20, negative_cutoff: float = -0.20) -> str:
    if score >= positive_cutoff:
        return "Positive"
    if score <= negative_cutoff:
        return "Negative"
    return "Neutral"


def detect_themes(review: str) -> list[str]:
    """A review can contribute to multiple themes."""
    text = str(review)
    found = [theme for theme, patterns in COMPILED_THEMES.items() if any(p.search(text) for p in patterns)]
    return found or ["Other / general"]


def analyse_reviews(df: pd.DataFrame, text_col: str, product_col: str | None = None,
                    rating_col: str | None = None) -> pd.DataFrame:
    """Clean, score and theme-tag a CSV with a user-selected text column."""
    if text_col not in df.columns:
        raise ValueError("Please select a valid review-text column.")
    if df.empty:
        raise ValueError("The file has no review rows.")
    clean = pd.DataFrame({"review_text": df[text_col].fillna("").astype(str).str.strip()})
    clean = clean[(clean["review_text"] != "") & (clean["review_text"].str.len() >= 4)].copy()
    if clean.empty:
        raise ValueError("No usable review text found (at least 4 characters per review).")
    if len(clean) > 5000:
        raise ValueError("For this public demo, please upload 5,000 reviews or fewer.")
    clean["source_row"] = clean.index + 2
    if product_col and product_col in df.columns:
        clean["product"] = df.loc[clean.index, product_col].fillna("Unspecified").astype(str).str.strip()
        clean.loc[clean["product"] == "", "product"] = "Unspecified"
    else:
        clean["product"] = "All products"
    if rating_col and rating_col in df.columns:
        clean["rating"] = pd.to_numeric(df.loc[clean.index, rating_col], errors="coerce")
    else:
        clean["rating"] = float("nan")
    clean["sentiment_score"] = clean["review_text"].map(lambda txt: float(TextBlob(txt).sentiment.polarity))
    clean["sentiment"] = clean["sentiment_score"].map(sentiment_label)
    clean["themes"] = clean["review_text"].map(detect_themes)
    return clean.reset_index(drop=True)


def theme_breakdown(analysed: pd.DataFrame) -> pd.DataFrame:
    exploded = analysed[["themes", "sentiment"]].explode("themes").rename(columns={"themes": "theme"})
    if exploded.empty:
        return pd.DataFrame(columns=["theme", "Positive", "Neutral", "Negative", "Total"])
    counts = pd.crosstab(exploded["theme"], exploded["sentiment"])
    for label in ("Positive", "Neutral", "Negative"):
        if label not in counts.columns:
            counts[label] = 0
    counts = counts[["Positive", "Neutral", "Negative"]]
    counts["Total"] = counts.sum(axis=1)
    return counts.reset_index().sort_values(["Total", "Negative"], ascending=False).reset_index(drop=True)


def discover_topics(texts: list[str], requested_topics: int = 8) -> list[dict]:
    """Fit an unsupervised NMF model to discover recurring language clusters.

    Topic labels are keyword descriptions, not verified customer pain-point labels.
    """
    safe = [str(x) for x in texts if isinstance(x, str) and len(x.strip()) >= 4]
    if len(safe) < 8:
        return []
    stop_words = set(TfidfVectorizer(stop_words="english").get_stop_words()) | set(TOPIC_STOPWORDS)
    tfidf = TfidfVectorizer(
        stop_words=list(stop_words), ngram_range=(1, 2),
        min_df=2, max_df=0.90, max_features=900, strip_accents="unicode",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
    )
    try:
        X = tfidf.fit_transform(safe)
    except ValueError:
        return []
    max_topics = min(requested_topics, X.shape[0] - 1, X.shape[1])
    if max_topics < 2:
        return []
    model = NMF(n_components=max_topics, init="nndsvda", random_state=42, max_iter=350)
    weights = model.fit_transform(X)
    terms = tfidf.get_feature_names_out()
    topics: list[dict] = []
    for idx, comp in enumerate(model.components_):
        strongest = comp.argsort()[::-1]
        top_words = [str(terms[i]) for i in strongest[:6] if comp[i] > 0]
        if not top_words:
            continue
        # Show illustrative excerpts where this cluster is strongest.
        matching = [i for i, row in enumerate(weights) if int(row.argmax()) == idx and row.max() > 0]
        exemplars = sorted(matching, key=lambda i: float(weights[i, idx]), reverse=True)[:3]
        topics.append({
            "name": f"Topic {idx + 1}",
            "keywords": top_words,
            "reviews": len(matching),
            "examples": [safe[i] for i in exemplars],
        })
    return sorted(topics, key=lambda x: x["reviews"], reverse=True)


def top_theme(analysed: pd.DataFrame, sentiment: str) -> tuple[str, int]:
    subset = analysed.loc[analysed["sentiment"] == sentiment, "themes"]
    votes = Counter(theme for labels in subset for theme in labels if theme != "Other / general")
    return votes.most_common(1)[0] if votes else ("No clear theme", 0)
