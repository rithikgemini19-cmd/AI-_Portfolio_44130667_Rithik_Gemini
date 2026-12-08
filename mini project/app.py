import streamlit as st
import pandas as pd
import os
from groq import Groq

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Product Review Analyzer",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# CUSTOM TITLE
# --------------------------------

st.title("📊 AI Product Review Sentiment Analysis")

st.write(
    "Understand customer opinions using Artificial Intelligence"
)

# --------------------------------
# GROQ API CONFIGURATION
# --------------------------------

def get_groq_client():

    try:
        api_key = st.secrets["GROQ_API_KEY"]
        return Groq(api_key=api_key)

    except Exception:
        return None


# --------------------------------
# CSV UPLOAD
# --------------------------------

st.sidebar.header("⚙️ Dashboard Settings")

st.sidebar.subheader("📁 Upload Customer Reviews")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is None:

    st.info("👈 Please upload a CSV file to get started.")

    st.markdown("""
    ### Required CSV columns

    Your CSV file must contain:

    - `review_id`
    - `product`
    - `rating`
    - `review_text`
    - `review_date`
    """)

    st.stop()


# --------------------------------
# READ CSV
# --------------------------------

try:

    df = pd.read_csv(uploaded_file)

except Exception as e:

    st.error(f"Unable to read CSV file: {e}")
    st.stop()


# --------------------------------
# VALIDATE CSV
# --------------------------------

required_columns = [
    "review_id",
    "product",
    "rating",
    "review_text",
    "review_date"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    st.error(
        f"Missing required columns: {missing_columns}"
    )

    st.stop()


if df.empty:

    st.warning("The uploaded CSV file is empty.")
    st.stop()


df["rating"] = pd.to_numeric(
    df["rating"], errors="coerce"
)

df["review_text"] = df["review_text"].fillna("").astype(str)

df["product"] = df["product"].fillna("").astype(str)

df = df.dropna(subset=["rating"])

if df.empty:

    st.error("No valid ratings found in the CSV file.")
    st.stop()


if not df["rating"].between(1, 5).all():

    st.error("Ratings must be between 1 and 5.")

    st.stop()


# --------------------------------
# PRODUCT FILTER
# --------------------------------

st.sidebar.subheader("🔍 Product Filter")

products = ["All Products"] + sorted(
    df["product"].unique().tolist()
)

selected_product = st.sidebar.selectbox(
    "Select Product",
    products
)

if selected_product != "All Products":

    filtered_df = df[
        df["product"] == selected_product
    ].copy()

else:

    filtered_df = df.copy()


# --------------------------------
# BUSINESS OVERVIEW
# --------------------------------

st.header("📊 Business Overview")

col1, col2, col3, col4 = st.columns(4)

total_reviews = len(filtered_df)

average_rating = filtered_df["rating"].mean()

total_products = filtered_df["product"].nunique()

positive_ratings = (
    filtered_df["rating"] >= 4
).sum()

positive_percentage = (
    positive_ratings / total_reviews * 100
    if total_reviews > 0 else 0
)

col1.metric(
    "Total Reviews",
    total_reviews
)

col2.metric(
    "Average Rating",
    round(average_rating, 2)
)

col3.metric(
    "Total Products",
    total_products
)

col4.metric(
    "Positive Ratings",
    f"{positive_percentage:.1f}%"
)


st.divider()


# --------------------------------
# CUSTOMER REVIEWS
# --------------------------------

st.header("📝 Customer Reviews")

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)


# --------------------------------
# RATING ANALYSIS
# --------------------------------

st.header("⭐ Product Rating Analysis")

rating_counts = (
    filtered_df["rating"]
    .value_counts()
    .sort_index()
)

st.bar_chart(rating_counts)


# --------------------------------
# SENTIMENT ANALYSIS
# --------------------------------

st.header("🤖 AI Sentiment Analysis")

if "sentiment" not in filtered_df.columns:

    filtered_df["sentiment"] = "Not Analyzed"


client = get_groq_client()

if client is None:

    st.warning(
        "Groq API key not configured. "
        "Add GROQ_API_KEY to .streamlit/secrets.toml."
    )

else:

    if st.button("🚀 Analyze Reviews with Groq AI"):

        sentiments = []

        progress = st.progress(0)

        status = st.empty()

        for index, row in enumerate(
            filtered_df.itertuples(index=False)
        ):

            status.write(
                f"Analyzing review {index + 1} "
                f"of {total_reviews}..."
            )

            try:

                response = client.chat.completions.create(

                    model="llama-3.3-70b-versatile",

                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Classify the customer review as "
                                "Positive, Negative, or Neutral. "
                                "Return only one of these three words."
                            )
                        },
                        {
                            "role": "user",
                            "content": str(row.review_text)
                        }
                    ],

                    temperature=0,
                    max_tokens=10
                )

                sentiment = (
                    response.choices[0]
                    .message.content.strip().capitalize()
                )

                if sentiment not in [
                    "Positive",
                    "Negative",
                    "Neutral"
                ]:

                    sentiment = "Neutral"

            except Exception as e:

                st.error(
                    f"Error analyzing review {index + 1}: {e}"
                )

                sentiment = "Error"

            sentiments.append(sentiment)

            progress.progress(
                (index + 1) / total_reviews
            )

        filtered_df["sentiment"] = sentiments

        status.success("Sentiment analysis completed!")

        st.session_state["analyzed_reviews"] = filtered_df.copy()

        st.rerun()


# --------------------------------
# DISPLAY SENTIMENT RESULTS
# --------------------------------

if "analyzed_reviews" in st.session_state:

    result_df = st.session_state["analyzed_reviews"]

    st.subheader("📈 Sentiment Distribution")

    sentiment_counts = (
        result_df["sentiment"].value_counts()
    )

    st.bar_chart(sentiment_counts)

    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------
    # DOWNLOAD RESULTS
    # --------------------------------

    csv_data = result_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Analyzed CSV",
        data=csv_data,
        file_name="analyzed_product_reviews.csv",
        mime="text/csv"
    )

    st.success(
        "Your AI Product Review Analyzer is ready!"
    )