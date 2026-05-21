from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.analytics import complaint_categories, emerging_trends, monthly_complaints, product_comparison, review_volume, sentiment_distribution, sentiment_trend
from src.data_processing import clean_dataset, profile_dataset
from src.nlp_engine import cluster_complaints, enrich_reviews, generate_recommendations, generate_summary
from src.ui import complaint_bar, apply_theme, metric_card, monthly_complaint_chart, product_chart, sentiment_bar, sentiment_trend_chart, volume_chart, wordcloud_image


SAMPLE_PATH = Path("sample_data/customer_reviews_sample.csv")


@st.cache_data(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)


@st.cache_data(show_spinner=False)
def process_reviews(raw: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_dataset(raw)
    return enrich_reviews(cleaned)


def filter_reviews(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.subheader("Filters")
    sentiments = st.sidebar.multiselect("Sentiment", options=["Positive", "Neutral", "Negative"], default=["Positive", "Neutral", "Negative"])
    product_options = sorted(df["product"].unique())
    products = st.sidebar.multiselect("Product", options=product_options, default=product_options)
    min_rating, max_rating = st.sidebar.slider("Rating range", 0.0, 5.0, (0.0, 5.0), 0.5)
    keyword = st.sidebar.text_input("Keyword search")
    categories = sorted(set(", ".join(df["complaint_category"]).split(", ")))
    selected_categories = st.sidebar.multiselect("Complaint category", options=categories, default=categories)

    filtered = df[df["sentiment"].isin(sentiments) & df["product"].isin(products) & df["rating"].between(min_rating, max_rating)].copy()
    if keyword:
        filtered = filtered[filtered["review_text"].str.contains(keyword, case=False, na=False)]
    if selected_categories:
        pattern = "|".join(selected_categories)
        filtered = filtered[filtered["complaint_category"].str.contains(pattern, case=False, na=False, regex=True)]
    return filtered


def sidebar_data_loader() -> pd.DataFrame | None:
    st.sidebar.title("ReviewPulse AI")
    st.sidebar.caption("Customer Review Intelligence")
    uploaded = st.sidebar.file_uploader("Upload review CSV", type=["csv"])
    use_sample = st.sidebar.toggle("Use sample dataset", value=uploaded is None)

    try:
        if uploaded is not None:
            return load_csv(uploaded)
        if use_sample and SAMPLE_PATH.exists():
            return pd.read_csv(SAMPLE_PATH)
    except Exception as exc:
        st.sidebar.error(f"Could not load CSV: {exc}")
    return None


def render_empty_state() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>ReviewPulse AI</h1>
            <p>Upload a CSV of customer reviews to unlock sentiment, complaints, product risks, and executive-ready recommendations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("Use the sidebar to upload a CSV or enable the sample dataset.")


def render_kpis(df: pd.DataFrame) -> None:
    total = len(df)
    negative_rate = (df["sentiment"] == "Negative").mean() if total else 0
    complaint_rate = df["is_complaint"].mean() if total else 0
    spam_rate = df["possible_spam"].mean() if total else 0

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Reviews", f"{total:,}", "Filtered review volume")
    with col2:
        metric_card("Avg Rating", f"{df['rating'].mean():.2f}", "Across selected reviews")
    with col3:
        metric_card("Complaint Rate", f"{complaint_rate:.0%}", "Reviews with detected issues")
    with col4:
        metric_card("Spam Risk", f"{spam_rate:.0%}", "Heuristic suspicious reviews")

    col5, col6, col7 = st.columns(3)
    with col5:
        metric_card("Negative Rate", f"{negative_rate:.0%}", "Potential recovery queue")
    with col6:
        metric_card("Emotional Reviews", f"{int(df['highly_emotional'].sum()):,}", "High urgency language")
    with col7:
        metric_card("Products", f"{df['product'].nunique():,}", "Products in current view")


def render_dashboard(df: pd.DataFrame) -> None:
    profile = profile_dataset(df)
    st.markdown(
        f"""
        <div class="hero">
            <h1>ReviewPulse AI</h1>
            <p>{profile.rows:,} reviews across {profile.products:,} products from {profile.date_min} to {profile.date_max}. Transformer-powered intelligence for product, support, and growth teams.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    filtered = filter_reviews(df)
    if filtered.empty:
        st.warning("No reviews match the current filters.")
        return

    render_kpis(filtered)
    st.markdown("### AI Executive Summary")
    st.markdown(f'<div class="insight-box">{generate_summary(filtered)}</div>', unsafe_allow_html=True)

    st.markdown("### Analytics")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(sentiment_bar(sentiment_distribution(filtered)), use_container_width=True)
    with col2:
        st.plotly_chart(volume_chart(review_volume(filtered)), use_container_width=True)

    col3, col4 = st.columns([1.2, 1])
    with col3:
        st.plotly_chart(sentiment_trend_chart(sentiment_trend(filtered)), use_container_width=True)
    with col4:
        st.plotly_chart(complaint_bar(complaint_categories(filtered)), use_container_width=True)

    st.plotly_chart(product_chart(product_comparison(filtered)), use_container_width=True)
    complaint_monthly = monthly_complaints(filtered)
    if not complaint_monthly.empty:
        st.plotly_chart(monthly_complaint_chart(complaint_monthly), use_container_width=True)

    st.markdown("### Complaint Intelligence")
    _, cluster_summary = cluster_complaints(filtered)
    col5, col6 = st.columns([1, 1])
    with col5:
        st.dataframe(cluster_summary, use_container_width=True, hide_index=True)
    with col6:
        st.dataframe(emerging_trends(filtered).head(8), use_container_width=True, hide_index=True)

    st.markdown("### Word Cloud")
    encoded = wordcloud_image(" ".join(filtered["review_text"].tolist()))
    if encoded:
        st.markdown(f'<img src="data:image/png;base64,{encoded}" style="width:100%;border-radius:8px;border:1px solid rgba(148,163,184,0.2);" />', unsafe_allow_html=True)

    st.markdown("### Business Recommendations")
    for recommendation in generate_recommendations(filtered):
        st.markdown(f'<div class="recommendation">{recommendation}</div>', unsafe_allow_html=True)

    st.markdown("### Dataset Preview")
    preview_columns = ["date", "platform", "product", "rating", "sentiment", "complaint_category", "complaint_phrases", "possible_spam", "highly_emotional", "review_text"]
    st.dataframe(filtered[preview_columns].head(500), use_container_width=True, hide_index=True)

    with st.expander("High emotion and spam review queue"):
        queue = filtered[filtered["highly_emotional"] | filtered["possible_spam"]]
        st.dataframe(queue[preview_columns].head(200), use_container_width=True, hide_index=True)


def main() -> None:
    apply_theme()
    raw = sidebar_data_loader()
    if raw is None:
        render_empty_state()
        return

    with st.spinner("Cleaning reviews and running AI analysis..."):
        try:
            df = process_reviews(raw)
        except Exception as exc:
            st.error(f"Unable to process dataset: {exc}")
            return

    render_dashboard(df)


if __name__ == "__main__":
    main()
