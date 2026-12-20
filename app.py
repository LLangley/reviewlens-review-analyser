"""ReviewLens: interactive ecommerce review sentiment and theme dashboard."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import hashlib

import altair as alt
import pandas as pd
import streamlit as st
from reviewlens import analyse_reviews, discover_topics, theme_breakdown, top_theme

st.set_page_config(page_title="ReviewLens | Ecommerce review intelligence", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1200px; padding-top:2rem;}
div[data-testid="stMetric"] {border:1px solid #e1e6ed; border-radius:12px; padding:12px;}
</style>
""", unsafe_allow_html=True)
st.caption("PRODUCT DISCOVERY · BEGINNER AI/NLP PORTFOLIO PROJECT")
st.title("🔎 ReviewLens")
st.subheader("Turn customer reviews into product insights")
st.write("Explore sentiment, recurring compliments and complaints, and language clusters in ecommerce reviews.")
st.caption("Independent portfolio experiment · Fictional demo data · No external AI API or paid service needed")

st.sidebar.header("Review data")
source = st.sidebar.radio("Choose a dataset", ["Built-in demo", "Upload a CSV"])
if source == "Built-in demo":
    data = (Path(__file__).parent / "data" / "demo_reviews.csv").read_bytes()
    st.sidebar.success("Fictional retail reviews are ready.")
    st.sidebar.download_button("Download demo CSV", data, "reviewlens_demo_reviews.csv", mime="text/csv")
else:
    upload = st.sidebar.file_uploader("Choose an English-language CSV", type="csv",
                                       help="Public demo limit: 5,000 review rows; 10 MB upload.")
    if upload is None:
        st.info("Choose a CSV in the sidebar or switch to the built-in demo.")
        st.stop()
    data = upload.getvalue()

try:
    raw = pd.read_csv(BytesIO(data), encoding="utf-8-sig", on_bad_lines="skip")
except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
    st.error("This CSV couldn't be read. Try saving it as a UTF-8 CSV.")
    st.stop()
if raw.empty:
    st.error("The CSV contains no review rows.")
    st.stop()
cols = list(raw.columns)

def preferred(names):
    for idx, col in enumerate(cols):
        if col.lower().strip() in names:
            return idx
    return 0

st.sidebar.divider()
st.sidebar.subheader("Map your columns")
text_col = st.sidebar.selectbox("Review text", cols,
    index=preferred(["review_text", "review", "review body", "text", "content", "comment"]))
option_cols = ["Not provided"] + cols
product_col = st.sidebar.selectbox("Product (optional)", option_cols,
    index=option_cols.index("product") if "product" in cols else 0)
rating_col = st.sidebar.selectbox("Star rating (optional)", option_cols,
    index=option_cols.index("rating") if "rating" in cols else 0)
product_col = None if product_col == "Not provided" else product_col
rating_col = None if rating_col == "Not provided" else rating_col

signature = hashlib.sha256(data + str((text_col, product_col, rating_col)).encode()).hexdigest()
if signature != st.session_state.get("signature"):
    st.session_state["signature"] = signature
    st.session_state.pop("results", None)
    st.session_state.pop("topics", None)

left, right = st.columns([2.2, 1])
with left:
    st.markdown(f"**Dataset ready:** {len(raw):,} rows · using the **{text_col}** column")
    st.caption("Sentiment: lexicon-based NLP · Themes: keyword rules · Topic discovery: unsupervised machine learning.")
with right:
    run = st.button("✨ Analyse reviews", type="primary", use_container_width=True)
auto = source == "Built-in demo" and st.query_params.get("demo") == "1"
if run or (auto and "results" not in st.session_state):
    try:
        with st.spinner("Analysing reviews…"):
            results = analyse_reviews(raw, text_col, product_col, rating_col)
            st.session_state["results"] = results
            st.session_state["topics"] = discover_topics(results["review_text"].tolist())
    except ValueError as error:
        st.error(str(error))
        st.stop()

if "results" not in st.session_state:
    st.info("Click **Analyse reviews** to turn the prepared demo dataset into an interactive dashboard.")
    c1,c2,c3=st.columns(3)
    c1.markdown("#### 💬 Sentiment\nPositive, neutral and negative feedback.")
    c2.markdown("#### 🗂️ Themes\nDelivery, quality, returns, and more.")
    c3.markdown("#### 🧠 Topics\nAutomatically discovered language clusters.")
    st.stop()

all_results = st.session_state["results"]
st.divider()
st.subheader("Your review dashboard")
c1,c2=st.columns(2)
with c1:
    sentiments=st.multiselect("Sentiment",["Positive","Neutral","Negative"],
                              default=["Positive","Neutral","Negative"])
with c2:
    products=sorted(all_results["product"].unique().tolist())
    selected=st.multiselect("Products", products, default=products)
view=all_results[all_results["sentiment"].isin(sentiments) &
                 all_results["product"].isin(selected)].copy()
if view.empty:
    st.warning("No reviews match these filters.")
    st.stop()
n=len(view)
counts=view["sentiment"].value_counts()
positive=int(counts.get("Positive",0))
negative=int(counts.get("Negative",0))
neutral=int(counts.get("Neutral",0))
m1,m2,m3,m4=st.columns(4)
m1.metric("Reviews",f"{n:,}")
m2.metric("Positive",f"{positive/n:.0%}",f"{positive:,} reviews")
m3.metric("Negative",f"{negative/n:.0%}",f"{negative:,} reviews",delta_color="inverse")
m4.metric("Neutral",f"{neutral/n:.0%}",f"{neutral:,} reviews")
overview,themes_tab,topics_tab,reviews_tab,about=st.tabs(
    ["📈 Overview","🗂️ Themes & evidence","🧠 Discovered topics","🔎 Review explorer","ℹ️ Method & limitations"]
)
with overview:
    a,b=st.columns([1,1.4],gap="large")
    with a:
        st.markdown("#### Sentiment distribution")
        chart_data=pd.DataFrame({"Sentiment":["Positive","Neutral","Negative"],
                                 "Reviews":[positive,neutral,negative]})
        chart=alt.Chart(chart_data).mark_bar().encode(
            x=alt.X("Reviews:Q"),
            y=alt.Y("Sentiment:N",sort=["Positive","Neutral","Negative"]),
            color=alt.Color("Sentiment:N",scale=alt.Scale(
                domain=["Positive","Neutral","Negative"],
                range=["#14866d","#9ca3af","#d65e50"]),legend=None),
            tooltip=["Sentiment:N","Reviews:Q"]).properties(height=260)
        st.altair_chart(chart,use_container_width=True)
    with b:
        st.markdown("#### Most recurring themes")
        summary=theme_breakdown(view).head(10)
        if not summary.empty:
            chart=alt.Chart(summary).mark_bar(color="#367cb8").encode(
                x=alt.X("Total:Q",title="Review mentions"),
                y=alt.Y("theme:N",sort="-x",title=None),
                tooltip=["theme:N","Total:Q","Negative:Q","Positive:Q"]).properties(height=330)
            st.altair_chart(chart,use_container_width=True)
    neg_theme,neg_count=top_theme(view,"Negative")
    pos_theme,pos_count=top_theme(view,"Positive")
    a,b=st.columns(2)
    a.error(f"**Investigate:** {neg_theme}\n\nMentioned in {neg_count} negative reviews.")
    b.success(f"**Positive signal:** {pos_theme}\n\nMentioned in {pos_count} positive reviews.")
    st.caption("These are potential leads, not verified root causes or statistically representative findings.")

with themes_tab:
    st.markdown("#### Theme frequency and the reviews behind it")
    breakdown=theme_breakdown(view)
    st.dataframe(breakdown,hide_index=True,use_container_width=True)
    if not breakdown.empty:
        chosen=st.selectbox("Inspect a theme",breakdown["theme"].tolist())
        evidence=view[view["themes"].map(lambda x: chosen in x)]
        st.caption(f"{len(evidence)} reviews mention {chosen}; one review may match multiple themes.")
        for sentiment in ["Negative","Positive","Neutral"]:
            subset=evidence[evidence["sentiment"]==sentiment].head(8)
            with st.expander(f"{sentiment} examples ({sum(evidence['sentiment']==sentiment)})",
                             expanded=sentiment=="Negative"):
                if subset.empty:
                    st.caption("None in this selection.")
                for _,r in subset.iterrows():
                    st.markdown(f"> {r['review_text']}")
                    st.caption(f"{r['product']} · polarity {r['sentiment_score']:+.2f}")

with topics_tab:
    st.markdown("#### Discovering groups of language")
    st.write("TF-IDF + non-negative matrix factorisation groups recurring words and phrases. "
             "Clusters are computed from the full dataset rather than the current filters.")
    topics=st.session_state.get("topics",[])
    if not topics:
        st.info("Not enough varied review text to discover topics.")
    for topic in topics:
        with st.expander(f"{topic['name']}: {' · '.join(topic['keywords'][:3])} "
                         f"({topic['reviews']} reviews)"):
            st.write("**Characteristic phrases:** "+", ".join(topic["keywords"]))
            for example in topic["examples"]:
                st.markdown(f"> {example}")
    st.caption("Machine-discovered clusters need human validation.")

with reviews_tab:
    search=st.text_input("Search review text",placeholder="Try delivery, returns, basket…")
    matches=view.copy()
    if search:
        matches=matches[matches["review_text"].str.contains(search,case=False,regex=False,na=False)]
    matches["themes"]=matches["themes"].map(lambda t:"; ".join(t))
    st.dataframe(matches[["review_text","sentiment","sentiment_score","themes","product","rating"]],
                 hide_index=True,use_container_width=True)
    st.download_button("⬇ Download analysed CSV",
                       matches.to_csv(index=False).encode("utf-8-sig"),
                       file_name="reviewlens_analysed_reviews.csv",mime="text/csv")
    st.caption(f"Showing {len(matches):,} reviews.")

with about:
    st.markdown("""
### How it works
- **Sentiment:** TextBlob's lexicon/rule-based polarity scores, not a large language model.
- **Business themes:** transparent keyword matching in `reviewlens.py`.
- **Discovered topics:** unsupervised machine learning (TF-IDF plus NMF).
- **Star ratings:** shown for context but not used to classify review text.

### Important limitations
Sarcasm, mixed opinions and colloquial language can be misclassified. Keyword-based themes
are imperfect and machine-learned topics require human checking. Don't assume this sample
represents all customers or a particular retailer.

**Privacy:** The built-in data is fictional. Uploaded CSVs are processed on the hosting
server and not intentionally stored by this app. Never upload identifiable customer data,
confidential reviews or files you do not have permission to use.
""")
st.divider()
st.caption("ReviewLens · Portfolio learning project · Not affiliated with any retailer.")
