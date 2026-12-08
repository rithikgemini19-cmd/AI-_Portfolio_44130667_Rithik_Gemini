import streamlit as st
import pandas as pd
import json
import hashlib
import time
from groq import Groq


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AI Product Review Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 2. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.main {
    background-color: #0e1117;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1 {
    color: #ffffff;
    font-weight: 800;
}

h2, h3 {
    color: #ffffff;
}

[data-testid="stMetric"] {
    background-color: #20232b;
    border: 1px solid #383838;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stSidebar"] {
    background-color: #171a21;
}

.stButton button {
    border-radius: 8px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. APPLICATION HEADER
# ==========================================================

st.title("📊 AI Product Review Sentiment Analysis")

st.markdown(
    "### Understand customer opinions using Artificial Intelligence"
)

st.write(
    "An intelligent dashboard that analyzes customer reviews, "
    "product ratings and customer sentiments using Groq AI."
)


# ==========================================================
# 4. SESSION STATE
# ==========================================================

if "analysis_df" not in st.session_state:
    st.session_state.analysis_df = None

if "file_hash" not in st.session_state:
    st.session_state.file_hash = None


# ==========================================================
# 5. SIDEBAR
# ==========================================================

st.sidebar.title("⚙️ Dashboard Settings")

st.sidebar.markdown("---")

st.sidebar.subheader("📁 Upload Customer Reviews")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV file",
    type=["csv"],
    help="Upload a CSV file containing customer reviews."
)

st.sidebar.markdown("---")

st.sidebar.subheader("🔍 Product Filter")


# ==========================================================
# 6. NO DEFAULT DATASET
# ==========================================================

if uploaded_file is None:

    st.session_state.analysis_df = None
    st.session_state.file_hash = None

    st.info(
        "👈 Upload your customer review CSV file "
        "using the sidebar to get started."
    )

    st.markdown("## 📋 Required CSV Format")

    st.write(
        "Your CSV file must contain the following columns:"
    )

    sample_df = pd.DataFrame({

        "review_id": [1, 2, 3],

        "product": [
            "Samsung Galaxy S24",
            "JBL Earbuds",
            "iPhone 16"
        ],

        "rating": [5, 4, 2],

        "review_text": [
            "Excellent product!",
            "Good sound quality.",
            "Poor battery life."
        ],

        "review_date": [
            "2026-01-10",
            "2026-02-15",
            "2026-03-20"
        ]

    })

    st.dataframe(
        sample_df,
        width="stretch",
        hide_index=True
    )

    csv_template = sample_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download CSV Template",
        data=csv_template,
        file_name="review_template.csv",
        mime="text/csv"
    )

    st.stop()


# ==========================================================
# 7. READ UPLOADED CSV
# ==========================================================

try:

    file_bytes = uploaded_file.getvalue()

    current_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    df = pd.read_csv(uploaded_file)

except Exception as error:

    st.error(
        f"Unable to read CSV file: {error}"
    )

    st.stop()


# ==========================================================
# 8. RESET OLD RESULTS WHEN FILE CHANGES
# ==========================================================

if st.session_state.file_hash != current_hash:

    st.session_state.file_hash = current_hash

    st.session_state.analysis_df = None


# ==========================================================
# 9. VALIDATE CSV COLUMNS
# ==========================================================

df.columns = [
    str(column).strip().lower()
    for column in df.columns
]

required_columns = [
    "review_id",
    "product",
    "rating",
    "review_text",
    "review_date"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        f"Missing required columns: {missing_columns}"
    )

    st.info(
        "Please check your CSV file and upload it again."
    )

    st.stop()


if df.empty:

    st.error("The uploaded CSV file is empty.")

    st.stop()


# ==========================================================
# 10. DATA CLEANING
# ==========================================================

df["product"] = (
    df["product"]
    .fillna("")
    .astype(str)
    .str.strip()
)

df["review_text"] = (
    df["review_text"]
    .fillna("")
    .astype(str)
    .str.strip()
)

df["rating"] = pd.to_numeric(
    df["rating"],
    errors="coerce"
)

df["review_date"] = pd.to_datetime(
    df["review_date"],
    errors="coerce"
)

df = df.dropna(
    subset=["rating"]
)

df = df[
    (df["product"] != "") &
    (df["review_text"] != "")
]

if df.empty:

    st.error(
        "No valid customer reviews were found."
    )

    st.stop()


if not df["rating"].between(1, 5).all():

    st.error(
        "Ratings must be between 1 and 5."
    )

    st.stop()


df["rating"] = df["rating"].astype(int)

df = df.reset_index(drop=True)


# ==========================================================
# 11. PRODUCT FILTER
# ==========================================================

products = sorted(
    df["product"].unique().tolist()
)

selected_product = st.sidebar.selectbox(
    "Select Product",
    ["All Products"] + products
)

if selected_product == "All Products":

    filtered_df = df.copy()

else:

    filtered_df = df[
        df["product"] == selected_product
    ].copy()


# ==========================================================
# 12. BUSINESS OVERVIEW
# ==========================================================

st.divider()

st.header("📊 Business Overview")

total_reviews = len(filtered_df)

average_rating = filtered_df["rating"].mean()

total_products = filtered_df["product"].nunique()

positive_ratings = (
    (filtered_df["rating"] >= 4).sum()
)

positive_percentage = (
    positive_ratings / total_reviews
) * 100

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Total Reviews",
        total_reviews
    )

with col2:

    st.metric(
        "Average Rating",
        round(average_rating, 2)
    )

with col3:

    st.metric(
        "Total Products",
        total_products
    )

with col4:

    st.metric(
        "Positive Ratings",
        f"{positive_percentage:.1f}%"
    )


# ==========================================================
# 13. CUSTOMER REVIEWS
# ==========================================================

st.divider()

st.header("📝 Customer Reviews")

st.dataframe(
    filtered_df,
    width="stretch",
    hide_index=True
)


# ==========================================================
# 14. PRODUCT RATING ANALYSIS
# ==========================================================

st.divider()

st.header("⭐ Product Rating Analysis")

rating_counts = (
    filtered_df["rating"]
    .value_counts()
    .sort_index()
)

rating_col1, rating_col2 = st.columns(2)

with rating_col1:

    st.subheader("Rating Distribution")

    st.bar_chart(
        rating_counts
    )

with rating_col2:

    st.subheader("Rating Summary")

    rating_summary = pd.DataFrame({

        "Rating": [1, 2, 3, 4, 5],

        "Description": [
            "Very Poor",
            "Poor",
            "Average",
            "Good",
            "Excellent"
        ]

    })

    st.dataframe(
        rating_summary,
        width="stretch",
        hide_index=True
    )


# ==========================================================
# 15. PRODUCT-WISE COMPARISON
# ==========================================================

st.divider()

st.header("📦 Product Comparison")

product_comparison = (
    filtered_df
    .groupby("product")
    .agg(
        Total_Reviews=("rating", "count"),
        Average_Rating=("rating", "mean")
    )
    .reset_index()
)

product_comparison["Average_Rating"] = (
    product_comparison["Average_Rating"].round(2)
)

st.dataframe(
    product_comparison,
    width="stretch",
    hide_index=True
)

st.subheader("Average Product Ratings")

st.bar_chart(
    product_comparison.set_index("product")[
        "Average_Rating"
    ]
)


# ==========================================================
# 16. GROQ API CONNECTION
# ==========================================================

def get_groq_client():

    try:

        api_key = st.secrets["GROQ_API_KEY"]

        if not api_key:
            return None

        return Groq(
            api_key=api_key
        )

    except Exception:

        return None


client = get_groq_client()


# ==========================================================
# 17. AI SENTIMENT ANALYSIS
# ==========================================================

st.divider()

st.header("🤖 AI Sentiment Analysis")

st.write(
    "Analyze customer opinions using Groq's Large Language Model."
)


if client is None:

    st.warning(
        "Groq API key is not configured. "
        "Please configure your secrets.toml file."
    )

else:

    st.success(
        "Groq API connection is configured."
    )


    # ------------------------------------------------------
    # ANALYSIS BUTTON
    # ------------------------------------------------------

    if st.button(
        "🚀 Analyze Customer Reviews",
        type="primary",
        width="stretch"
    ):

        total = len(df)

        batch_size = 10

        sentiments = []

        progress = st.progress(0)

        status = st.empty()

        model_name = st.secrets.get(
            "GROQ_MODEL",
            "llama-3.3-70b-versatile"
        )

        for start in range(
            0,
            total,
            batch_size
        ):

            batch = df.iloc[
                start:start + batch_size
            ]

            review_items = []

            for index, row in batch.iterrows():

                review_items.append({

                    "id": int(index),

                    "review": row["review_text"]

                })


            prompt = f"""
You are an expert customer review sentiment analyzer.

Analyze each customer review.

Classify the sentiment into exactly one of these:

Positive
Negative
Neutral

Definitions:

Positive:
The customer is satisfied with the product.

Negative:
The customer is dissatisfied with the product.

Neutral:
The review expresses a mixed or neutral opinion.

Return only valid JSON.

Required format:

{{
    "results": [
        {{
            "id": 0,
            "sentiment": "Positive"
        }}
    ]
}}

Customer Reviews:

{json.dumps(review_items, ensure_ascii=False)}
"""

            try:

                response = client.chat.completions.create(

                    model=model_name,

                    messages=[

                        {
                            "role": "system",

                            "content": (
                                "You are a professional "
                                "customer sentiment analysis AI. "
                                "Return valid JSON only."
                            )
                        },

                        {
                            "role": "user",

                            "content": prompt
                        }

                    ],

                    temperature=0,

                    max_tokens=2000,

                    response_format={
                        "type": "json_object"
                    }

                )

                result = json.loads(
                    response.choices[0].message.content
                )

                result_map = {}

                for item in result.get("results", []):

                    try:

                        review_id = int(item["id"])

                        sentiment = str(
                            item["sentiment"]
                        ).strip().capitalize()

                        if sentiment in [
                            "Positive",
                            "Negative",
                            "Neutral"
                        ]:

                            result_map[review_id] = sentiment

                    except (
                        ValueError,
                        KeyError,
                        TypeError
                    ):

                        continue


                for item in review_items:

                    sentiment = result_map.get(
                        item["id"],
                        "Unclassified"
                    )

                    sentiments.append(sentiment)


            except Exception as error:

                st.error(
                    f"Groq API error: {error}"
                )

                sentiments.extend(
                    ["Unclassified"] * len(batch)
                )


            completed = min(
                start + len(batch),
                total
            )

            progress.progress(
                completed / total
            )

            status.write(
                f"Analyzing reviews: {completed}/{total}"
            )


        # --------------------------------------------------
        # SAVE ANALYSIS
        # --------------------------------------------------

        analyzed_df = df.copy()

        analyzed_df["sentiment"] = sentiments

        st.session_state.analysis_df = analyzed_df

        status.success(
            "AI sentiment analysis completed!"
        )

        st.rerun()


# ==========================================================
# 18. DISPLAY SENTIMENT RESULTS
# ==========================================================

if st.session_state.analysis_df is not None:

    result_df = st.session_state.analysis_df.copy()

    if selected_product == "All Products":

        display_df = result_df.copy()

    else:

        display_df = result_df[
            result_df["product"] == selected_product
        ].copy()


    st.divider()

    st.header("📈 Sentiment Analysis Results")


    # ------------------------------------------------------
    # SENTIMENT COUNTS
    # ------------------------------------------------------

    sentiment_counts = (
        display_df["sentiment"]
        .value_counts()
    )

    positive_count = int(
        sentiment_counts.get("Positive", 0)
    )

    negative_count = int(
        sentiment_counts.get("Negative", 0)
    )

    neutral_count = int(
        sentiment_counts.get("Neutral", 0)
    )


    # ------------------------------------------------------
    # SENTIMENT METRICS
    # ------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "😊 Positive Reviews",
        positive_count
    )

    col2.metric(
        "😞 Negative Reviews",
        negative_count
    )

    col3.metric(
        "😐 Neutral Reviews",
        neutral_count
    )


    # ------------------------------------------------------
    # SENTIMENT CHART
    # ------------------------------------------------------

    st.subheader(
        "Sentiment Distribution"
    )

    st.bar_chart(
        sentiment_counts
    )


    # ------------------------------------------------------
    # SENTIMENT PERCENTAGES
    # ------------------------------------------------------

    st.subheader(
        "Sentiment Percentage"
    )

    classified_count = (
        positive_count +
        negative_count +
        neutral_count
    )

    if classified_count > 0:

        percentages = pd.Series({

            "Positive": (
                positive_count / classified_count
            ) * 100,

            "Negative": (
                negative_count / classified_count
            ) * 100,

            "Neutral": (
                neutral_count / classified_count
            ) * 100

        })

        st.bar_chart(
            percentages
        )


    # ------------------------------------------------------
    # PRODUCT-WISE SENTIMENT
    # ------------------------------------------------------

    st.divider()

    st.subheader(
        "Product-wise Sentiment Analysis"
    )

    product_sentiment = pd.crosstab(

        display_df["product"],

        display_df["sentiment"]

    )

    st.dataframe(
        product_sentiment,
        width="stretch"
    )


    # ------------------------------------------------------
    # DETAILED AI RESULTS
    # ------------------------------------------------------

    st.divider()

    st.subheader(
        "Detailed AI Analysis"
    )

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True
    )


    # ======================================================
    # 19. DOWNLOAD ANALYZED CSV
    # ======================================================

    st.divider()

    st.header("⬇️ Download Analysis")

    download_data = display_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(

        label="Download AI Analyzed CSV",

        data=download_data,

        file_name="AI_Product_Review_Analysis.csv",

        mime="text/csv",

        width="stretch"

    )


# ==========================================================
# 20. FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">

    <h4>AI Product Review Sentiment Analysis</h4>

    Developed using Python, Streamlit, Pandas and Groq AI.

    </div>
    """,
    unsafe_allow_html=True
)