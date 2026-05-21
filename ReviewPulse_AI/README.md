# ReviewPulse AI

ReviewPulse AI is a modern customer review intelligence dashboard built with Python and Streamlit. It analyzes CSV review exports from marketplaces, app stores, e-commerce sites, and support channels to uncover sentiment, recurring complaints, emerging risks, fake/spam reviews, and business recommendations.

## Features

- HuggingFace Transformer sentiment classification with Positive, Negative, and Neutral labels
- Complaint phrase extraction and clustering with TF-IDF and KMeans
- AI-style executive review summaries and business recommendations
- Sentiment trends, review volume, monthly complaint trends, product comparison charts, and word cloud
- Search and filters for sentiment, product, rating, keyword, and complaint category
- Spam/fake review heuristics and highly emotional review detection
- Professional dark Streamlit dashboard with Plotly analytics
- Robust CSV cleaning, dataset preview, and sample dataset

## Folder Structure

```text
reviewpulse-ai/
├── app.py
├── requirements.txt
├── README.md
├── sample_data/
│   └── customer_reviews_sample.csv
└── src/
    ├── __init__.py
    ├── analytics.py
    ├── data_processing.py
    ├── nlp_engine.py
    └── ui.py
```

## Expected CSV Format

The app works best with these columns:

| column | description |
| --- | --- |
| review_text | Customer review body |
| rating | Numeric rating, usually 1-5 |
| product | Product, app, SKU, or service name |
| date | Review date |
| platform | Review source such as Amazon, Flipkart, Google Play, Website |
| customer_id | Optional customer or reviewer identifier |

Alternative column names such as `review`, `comment`, `body`, `stars`, `score`, `item`, `sku`, `created_at`, or `review_date` are automatically mapped.

## Local Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader punkt stopwords
python -m spacy download en_core_web_sm
streamlit run app.py
```

If the spaCy model is unavailable, the app falls back to a lighter rule-based phrase extractor.

## Streamlit Cloud Deployment

1. Push this project to a GitHub repository.
2. Go to [Streamlit Community Cloud](https://streamlit.io/cloud).
3. Create a new app from the repository.
4. Set the main file path to `app.py`.
5. Deploy.

For large deployments, consider using a smaller HuggingFace sentiment model or precomputing sentiment offline.

## Notes

- The first sentiment run may take time while the HuggingFace model downloads.
- Transformer inference is cached with `st.cache_resource`.
- Upload size and runtime limits depend on your Streamlit Cloud plan.
