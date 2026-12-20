# 🔎 ReviewLens — Ecommerce Review Analyser

A beginner-friendly, public **Python + Streamlit** app for exploring customer review sentiment, ecommerce themes, and automatically discovered language clusters.

**[Deploy this app for free on Streamlit Community Cloud](https://share.streamlit.io/)**

## Features

- Click **Analyse reviews** to process 126 preloaded *fictional* reviews.
- See positive, neutral and negative sentiment charts.
- Spot frequently mentioned themes, such as delivery, returns, quality, sizing and checkout.
- Inspect actual review examples associated with each theme.
- Explore unsupervised machine-learning topic clusters.
- Filter by product and sentiment, search reviews, and export CSV.
- Upload your own UTF-8 CSV (up to 5,000 reviews and 10 MB).
- Append `?demo=1` to the deployed app URL to open **directly onto the analysed dashboard**.

## Launch on Streamlit Community Cloud

1. Sign into [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
2. Create a new app from the repository **`LLangley/reviewlens-review-analyser`**.
3. Set **branch** to `main` and **main file path** to `app.py`.
4. Choose a public app subdomain and select **Deploy**.
5. On your published app, click **Analyse reviews**. For LinkedIn, share the public URL with `?demo=1` at the end.

Streamlit installs the Python packages listed in `requirements.txt` on deployment.

## How it works

| Component | Method | Limitations |
| --- | --- | --- |
| Sentiment | TextBlob lexicon/rule-based NLP | May misread sarcasm or mixed opinions |
| Business themes | Auditable keyword matching in `reviewlens.py` | Themes may be missed or falsely tagged |
| Discovered topics | TF-IDF plus NMF unsupervised machine learning | Clusters require human interpretation |

**This is not a generative LLM app.** There is no API key or paid external AI dependency. The demo reviews are **entirely fictional**; do not present the results as actual customer research. Review accuracy before making product decisions.

## Try another CSV

Supply an English-language UTF-8 CSV with a column containing review text. You choose the text column, plus optional product and rating columns.

```csv
review_text,product,rating
"Fast delivery and excellent value",Desk lamp,5
"Arrived late with damaged packaging",Desk lamp,2
"The listed dimensions are 30 cm wide",Desk lamp,3
```

**Privacy:** Don't upload confidential customer data, personally identifying information or datasets you lack permission to share. Uploads are processed on the server running the app; this project doesn't intentionally persist uploaded CSVs to a database.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## About

A Product Owner portfolio learning project demonstrating a practical ecommerce use case, elementary NLP, machine learning, dashboard building and customer-led investigation. Not associated with The Range or any other retailer.
