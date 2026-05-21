from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import pipeline


COMPLAINT_PATTERNS: Dict[str, List[str]] = {
    "Battery": ["battery drain", "battery issue", "poor battery", "battery backup", "charging"],
    "Heating": ["heating issue", "overheating", "gets hot", "heat", "warm"],
    "Delivery": ["poor delivery", "late delivery", "delayed", "damaged package", "packaging"],
    "Support": ["bad customer support", "support", "service center", "refund", "replacement"],
    "Performance": ["slow performance", "lag", "hang", "crash", "freeze", "bug"],
    "Quality": ["poor quality", "defective", "broken", "cheap", "scratch"],
    "Price": ["expensive", "overpriced", "not worth", "costly"],
    "Camera": ["camera issue", "blur", "photo quality", "video quality"],
    "Display": ["display issue", "screen", "brightness", "touch"],
}

NEGATIVE_CUES = (
    "bad", "poor", "worst", "issue", "problem", "broken", "defective", "slow", "late", "delay",
    "refund", "return", "not working", "disappointed",
)

EMOTIONAL_CUES = (
    "angry", "furious", "hate", "terrible", "awful", "worst", "love", "amazing", "excellent",
    "disappointed", "frustrated",
)


@lru_cache(maxsize=1)
def get_sentiment_pipeline():
    return pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", truncation=True)


def _map_transformer_label(label: str, score: float, rating: float) -> str:
    clean = label.lower()
    if "positive" in clean:
        return "Positive"
    if "negative" in clean:
        return "Negative"
    if "neutral" in clean:
        return "Neutral"
    if rating >= 4:
        return "Positive"
    if rating <= 2:
        return "Negative"
    if score < 0.55:
        return "Neutral"
    return "Neutral"


def classify_sentiment(df: pd.DataFrame, batch_size: int = 32) -> pd.DataFrame:
    df = df.copy()
    texts = df["review_text"].astype(str).tolist()

    try:
        classifier = get_sentiment_pipeline()
        labels: List[str] = []
        scores: List[float] = []
        for start in range(0, len(texts), batch_size):
            result = classifier(texts[start : start + batch_size])
            for offset, item in enumerate(result):
                rating = float(df.iloc[start + offset]["rating"])
                labels.append(_map_transformer_label(item["label"], float(item["score"]), rating))
                scores.append(float(item["score"]))
    except Exception:
        labels, scores = [], []
        for _, row in df.iterrows():
            text = str(row["review_text"]).lower()
            rating = float(row["rating"])
            if rating >= 4 and not any(cue in text for cue in NEGATIVE_CUES):
                labels.append("Positive")
                scores.append(0.72)
            elif rating <= 2 or any(cue in text for cue in NEGATIVE_CUES):
                labels.append("Negative")
                scores.append(0.70)
            else:
                labels.append("Neutral")
                scores.append(0.55)

    df["sentiment"] = labels[: len(df)]
    df["sentiment_confidence"] = scores[: len(df)]
    return df


def extract_problem_phrase(text: str) -> str:
    sentence = re.split(r"[.!?;]", text.strip())[0]
    words = sentence.split()
    if len(words) <= 7:
        return sentence.lower()
    for index, word in enumerate(words):
        if word.lower().strip(",.") in NEGATIVE_CUES:
            start = max(0, index - 2)
            end = min(len(words), index + 5)
            return " ".join(words[start:end]).lower()
    return " ".join(words[:7]).lower()


def detect_complaints(text: str) -> Tuple[str, str]:
    lowered = text.lower()
    matches = []
    phrases = []
    for category, patterns in COMPLAINT_PATTERNS.items():
        category_hits = [phrase for phrase in patterns if phrase in lowered]
        if category_hits:
            matches.append(category)
            phrases.extend(category_hits)

    if not matches and any(cue in lowered for cue in NEGATIVE_CUES):
        matches.append("General Experience")
        phrases.append(extract_problem_phrase(text))

    return ", ".join(matches) if matches else "No Complaint", ", ".join(dict.fromkeys(phrases)) if phrases else ""


def emotion_score(text: str) -> int:
    lowered = text.lower()
    punctuation_boost = min(text.count("!") + text.count("?"), 3)
    caps_boost = 1 if sum(1 for char in text if char.isupper()) > max(8, len(text) * 0.18) else 0
    cue_score = sum(1 for cue in EMOTIONAL_CUES if cue in lowered)
    return int(cue_score + punctuation_boost + caps_boost)


def spam_score(row: pd.Series) -> int:
    text = str(row["review_text"]).strip()
    lowered = text.lower()
    words = lowered.split()
    repeated_words = len(re.findall(r"\b(\w+)\b(?:\s+\1\b){2,}", lowered))
    link_count = lowered.count("http") + lowered.count("www.")
    very_short = len(words) <= 3
    promo_terms = any(term in lowered for term in ("free", "discount", "promo code", "whatsapp", "telegram"))
    duplicate_style = len(set(words)) <= max(2, len(words) // 3) if words else False
    return int(repeated_words > 0) + int(link_count > 0) + int(very_short) + int(promo_terms) + int(duplicate_style)


def enrich_reviews(df: pd.DataFrame) -> pd.DataFrame:
    df = classify_sentiment(df)
    complaint_data = df["review_text"].apply(detect_complaints)
    df["complaint_category"] = complaint_data.apply(lambda item: item[0])
    df["complaint_phrases"] = complaint_data.apply(lambda item: item[1])
    df["is_complaint"] = df["complaint_category"] != "No Complaint"
    df["emotion_score"] = df["review_text"].apply(emotion_score)
    df["highly_emotional"] = df["emotion_score"] >= 2
    df["spam_score"] = df.apply(spam_score, axis=1)
    df["possible_spam"] = df["spam_score"] >= 2
    return df


def cluster_complaints(df: pd.DataFrame, max_clusters: int = 6) -> Tuple[pd.DataFrame, pd.DataFrame]:
    complaints = df[df["is_complaint"]].copy()
    if len(complaints) < 3:
        complaints["complaint_cluster"] = complaints.get("complaint_category", "General")
        summary = complaints["complaint_cluster"].value_counts().reset_index()
        summary.columns = ["cluster", "count"] if not summary.empty else ["cluster", "count"]
        return complaints, summary

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1, max_features=800)
    matrix = vectorizer.fit_transform(complaints["review_text"])
    n_clusters = min(max_clusters, max(2, int(np.sqrt(len(complaints)))))
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    complaints["cluster_id"] = model.fit_predict(matrix)

    terms = np.array(vectorizer.get_feature_names_out())
    labels = {}
    for cluster_id in sorted(complaints["cluster_id"].unique()):
        center = model.cluster_centers_[cluster_id]
        top_terms = terms[center.argsort()[-3:]][::-1]
        labels[cluster_id] = " / ".join(term.title() for term in top_terms)

    complaints["complaint_cluster"] = complaints["cluster_id"].map(labels)
    summary = (
        complaints.groupby("complaint_cluster")
        .size()
        .sort_values(ascending=False)
        .reset_index(name="count")
        .rename(columns={"complaint_cluster": "cluster"})
    )
    return complaints, summary


def top_terms(texts: List[str], limit: int = 40) -> Counter:
    stop_words = {"the", "and", "for", "this", "that", "with", "was", "are", "but", "not", "have", "has", "very", "from", "product"}
    tokens = []
    for text in texts:
        tokens.extend(re.findall(r"[a-zA-Z][a-zA-Z]{2,}", text.lower()))
    return Counter(token for token in tokens if token not in stop_words).most_common(limit)


def generate_summary(df: pd.DataFrame) -> str:
    if df.empty:
        return "No reviews match the current filters."

    sentiment_counts = df["sentiment"].value_counts(normalize=True)
    dominant = sentiment_counts.idxmax()
    top_positive = top_terms(df[df["sentiment"] == "Positive"]["review_text"].tolist(), 5)
    top_complaints = (
        df[df["is_complaint"]]["complaint_category"].str.split(", ").explode().value_counts().head(3).index.tolist()
    )
    liked = ", ".join(term for term, _ in top_positive[:2]) or "core product experience"
    concerns = ", ".join(top_complaints) or "no major recurring complaints"
    return (
        f"Customer sentiment is mostly {dominant.lower()}, with positive reviews frequently mentioning {liked}. "
        f"The most visible recurring concerns are {concerns}. Prioritize these issues while protecting the experiences customers already praise."
    )


def generate_recommendations(df: pd.DataFrame) -> List[str]:
    if df.empty:
        return ["Upload or broaden filters to generate recommendations."]

    recommendations = []
    complaint_rate = float(df["is_complaint"].mean())
    negative_rate = float((df["sentiment"] == "Negative").mean())
    spam_rate = float(df["possible_spam"].mean())
    top_categories = df[df["is_complaint"]]["complaint_category"].str.split(", ").explode().value_counts().head(3)

    if not top_categories.empty:
        recommendations.append(f"Create a resolution sprint for {', '.join(top_categories.index.tolist())}; these themes dominate complaint volume.")
    if negative_rate > 0.25:
        recommendations.append("Route negative reviews into a customer recovery workflow within 24 hours to reduce churn risk.")
    if complaint_rate > 0.35:
        recommendations.append("Add complaint reason tags to support tickets so product and operations teams can track fixes weekly.")
    if spam_rate > 0.08:
        recommendations.append("Review suspicious submissions before using them in product quality or marketing decisions.")
    if not recommendations:
        recommendations.append("Sentiment is healthy; monitor emerging complaints and amplify praised product strengths in campaigns.")
    return recommendations
