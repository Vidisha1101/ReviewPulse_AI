from __future__ import annotations

import base64
from io import BytesIO

import pandas as pd
import plotly.express as px
import streamlit as st
from wordcloud import WordCloud


SENTIMENT_COLORS = {"Positive": "#38d996", "Neutral": "#f7c948", "Negative": "#ff5c7a"}


def apply_theme() -> None:
    st.set_page_config(page_title="ReviewPulse AI", page_icon="RP", layout="wide")
    st.markdown(
        """
        <style>
        :root { --line: rgba(148, 163, 184, 0.20); --muted: #93a4b8; --accent: #20d3b6; }
        .stApp {
            background: radial-gradient(circle at 10% 0%, rgba(32, 211, 182, 0.12), transparent 30%), linear-gradient(180deg, #080b12 0%, #0c111d 100%);
            color: #e5edf7;
        }
        [data-testid="stSidebar"] { background: #0b1020; border-right: 1px solid var(--line); }
        h1, h2, h3 { letter-spacing: 0; }
        .hero { padding: 20px 0 8px 0; }
        .hero h1 { font-size: 2.4rem; margin: 0; color: #f8fafc; }
        .hero p { margin: 8px 0 0 0; color: var(--muted); max-width: 900px; }
        .metric-card {
            background: linear-gradient(180deg, rgba(23, 32, 51, 0.96), rgba(15, 23, 42, 0.96));
            border: 1px solid var(--line); border-radius: 8px; padding: 18px; min-height: 112px;
            box-shadow: 0 16px 40px rgba(0, 0, 0, 0.24);
        }
        .metric-label { color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.08em; }
        .metric-value { color: #f8fafc; font-size: 1.9rem; font-weight: 750; margin-top: 8px; }
        .metric-help { color: var(--muted); font-size: 0.86rem; margin-top: 5px; }
        .insight-box { background: rgba(17, 24, 39, 0.86); border: 1px solid var(--line); border-left: 4px solid var(--accent); border-radius: 8px; padding: 18px; color: #dbeafe; }
        .recommendation { background: rgba(15, 23, 42, 0.88); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; margin-bottom: 8px; }
        div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 8px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, help_text: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_layout(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dbeafe",
        margin=dict(l=10, r=10, t=45, b=10),
        legend_title_text="",
    )
    return fig


def sentiment_bar(data: pd.DataFrame):
    fig = px.bar(data, x="sentiment", y="count", color="sentiment", color_discrete_map=SENTIMENT_COLORS, title="Sentiment Distribution", text_auto=True)
    return plot_layout(fig)


def sentiment_trend_chart(data: pd.DataFrame):
    fig = px.line(data, x="month", y="reviews", color="sentiment", markers=True, color_discrete_map=SENTIMENT_COLORS, title="Sentiment Trend")
    return plot_layout(fig)


def volume_chart(data: pd.DataFrame):
    fig = px.area(data, x="month", y="reviews", title="Review Volume")
    fig.update_traces(line_color="#20d3b6", fillcolor="rgba(32, 211, 182, 0.22)")
    return plot_layout(fig)


def complaint_bar(data: pd.DataFrame):
    fig = px.bar(data.head(10), x="count", y="category", orientation="h", title="Top Complaint Categories")
    fig.update_traces(marker_color="#ff5c7a")
    fig.update_yaxes(categoryorder="total ascending")
    return plot_layout(fig)


def monthly_complaint_chart(data: pd.DataFrame):
    fig = px.line(data, x="month", y="count", color="category", markers=True, title="Monthly Complaint Trends")
    return plot_layout(fig)


def product_chart(data: pd.DataFrame):
    fig = px.scatter(data, x="avg_rating", y="complaint_rate", size="reviews", color="negative_rate", hover_name="product", color_continuous_scale="Reds", title="Product Comparison")
    fig.update_layout(coloraxis_colorbar_title="Negative rate")
    return plot_layout(fig)


def wordcloud_image(text: str) -> str | None:
    if not text.strip():
        return None
    cloud = WordCloud(width=1200, height=520, background_color="#0b1020", colormap="Set2", max_words=100).generate(text)
    buffer = BytesIO()
    cloud.to_image().save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
