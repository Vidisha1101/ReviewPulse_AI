from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import pandas as pd


CANONICAL_COLUMNS: Dict[str, Iterable[str]] = {
    "review_text": ("review_text", "review", "reviews", "comment", "comments", "body", "text", "content"),
    "rating": ("rating", "ratings", "stars", "score", "review_rating"),
    "product": ("product", "product_name", "item", "item_name", "sku", "asin", "app", "service"),
    "date": ("date", "review_date", "created_at", "timestamp", "month"),
    "platform": ("platform", "source", "marketplace", "channel", "store"),
    "customer_id": ("customer_id", "user_id", "reviewer_id", "author", "customer"),
}


@dataclass(frozen=True)
class DatasetProfile:
    rows: int
    products: int
    date_min: str
    date_max: str
    avg_rating: float


def _normalize_name(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = {_normalize_name(col): col for col in df.columns}
    rename_map = {}

    for canonical, aliases in CANONICAL_COLUMNS.items():
        for alias in aliases:
            if alias in normalized:
                rename_map[normalized[alias]] = canonical
                break

    df = df.rename(columns=rename_map).copy()

    if "review_text" not in df.columns:
        text_like = [col for col in df.columns if df[col].dtype == "object"]
        if text_like:
            df = df.rename(columns={text_like[0]: "review_text"})

    if "review_text" not in df.columns:
        raise ValueError("CSV must include a review text column such as review_text, review, comment, or text.")

    defaults = {
        "rating": None,
        "product": "Unknown Product",
        "date": pd.Timestamp.today().normalize(),
        "platform": "Uploaded CSV",
        "customer_id": "",
    }
    for column, default in defaults.items():
        if column not in df.columns:
            df[column] = default

    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = standardize_columns(df)
    df = df.dropna(subset=["review_text"]).copy()
    df["review_text"] = df["review_text"].astype(str).str.strip()
    df = df[df["review_text"].str.len() > 0]
    df = df.drop_duplicates(subset=["review_text", "product"], keep="first")

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    if df["rating"].isna().all():
        df["rating"] = 0
    else:
        df["rating"] = df["rating"].fillna(df["rating"].median())

    df["rating"] = df["rating"].clip(lower=0, upper=5)
    df["product"] = df["product"].fillna("Unknown Product").astype(str).str.strip().replace("", "Unknown Product")
    df["platform"] = df["platform"].fillna("Uploaded CSV").astype(str).str.strip().replace("", "Uploaded CSV")
    df["customer_id"] = df["customer_id"].fillna("").astype(str)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["date"] = df["date"].fillna(pd.Timestamp.today().normalize())
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df["review_length"] = df["review_text"].str.len()
    df["word_count"] = df["review_text"].str.split().str.len()
    return df.reset_index(drop=True)


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    return DatasetProfile(
        rows=int(len(df)),
        products=int(df["product"].nunique()),
        date_min=df["date"].min().strftime("%Y-%m-%d"),
        date_max=df["date"].max().strftime("%Y-%m-%d"),
        avg_rating=float(df["rating"].mean()) if len(df) else 0.0,
    )
