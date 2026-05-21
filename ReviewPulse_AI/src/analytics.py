from __future__ import annotations

import pandas as pd


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    order = ["Positive", "Neutral", "Negative"]
    data = df["sentiment"].value_counts().reindex(order, fill_value=0).reset_index()
    data.columns = ["sentiment", "count"]
    return data


def sentiment_trend(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["month", "sentiment"]).size().reset_index(name="reviews").sort_values("month")


def review_volume(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("month").size().reset_index(name="reviews").sort_values("month")


def complaint_categories(df: pd.DataFrame) -> pd.DataFrame:
    complaints = df[df["is_complaint"]].copy()
    if complaints.empty:
        return pd.DataFrame(columns=["category", "count"])
    return (
        complaints.assign(category=complaints["complaint_category"].str.split(", "))
        .explode("category")
        .groupby("category")
        .size()
        .sort_values(ascending=False)
        .reset_index(name="count")
    )


def monthly_complaints(df: pd.DataFrame) -> pd.DataFrame:
    complaints = df[df["is_complaint"]].copy()
    if complaints.empty:
        return pd.DataFrame(columns=["month", "category", "count"])
    return (
        complaints.assign(category=complaints["complaint_category"].str.split(", "))
        .explode("category")
        .groupby(["month", "category"])
        .size()
        .reset_index(name="count")
        .sort_values("month")
    )


def product_comparison(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("product")
        .agg(
            reviews=("review_text", "count"),
            avg_rating=("rating", "mean"),
            negative_rate=("sentiment", lambda value: (value == "Negative").mean()),
            complaint_rate=("is_complaint", "mean"),
        )
        .reset_index()
        .sort_values("reviews", ascending=False)
    )


def emerging_trends(df: pd.DataFrame) -> pd.DataFrame:
    complaints = monthly_complaints(df)
    if complaints.empty or complaints["month"].nunique() < 2:
        return pd.DataFrame(columns=["category", "previous", "latest", "change"])

    months = sorted(complaints["month"].unique())
    previous_month, latest_month = months[-2], months[-1]
    pivot = complaints.pivot_table(index="category", columns="month", values="count", aggfunc="sum", fill_value=0)
    pivot["previous"] = pivot.get(previous_month, 0)
    pivot["latest"] = pivot.get(latest_month, 0)
    pivot["change"] = pivot["latest"] - pivot["previous"]
    return pivot.reset_index()[["category", "previous", "latest", "change"]].sort_values("change", ascending=False)
