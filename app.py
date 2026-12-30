
import streamlit as st
import pandas as pd
import joblib
from utils.text_cleaning import clean_text
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="😊",
    layout="wide"
)

# Load trained models
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Session history
if "history" not in st.session_state:
    st.session_state.history = []

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    font-size: 36px;
    font-weight: bold;
    color: #2563eb;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<p class="title">😊 Sentiment Analysis Dashboard</p>',
    unsafe_allow_html=True
)
st.markdown(
    '<p class="subtitle">NLP Powered Customer Review Analysis</p>',
    unsafe_allow_html=True
)

st.divider()

# Dashboard metrics
history = st.session_state.history

positive_count = sum(
    1 for item in history if item["sentiment"] == "positive"
)
negative_count = sum(
    1 for item in history if item["sentiment"] == "negative"
)
neutral_count = sum(
    1 for item in history if item["sentiment"] == "neutral"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Predictions", len(history))
col2.metric("Positive 😊", positive_count)
col3.metric("Negative 😞", negative_count)
col4.metric("Neutral 😐", neutral_count)

st.divider()

# Prediction section
st.subheader("🔍 Analyze Your Review")

review = st.text_area(
    "Enter your customer review:",
    placeholder="Example: This product is amazing and very helpful...",
    height=120
)

if st.button("🚀 Analyze Sentiment", use_container_width=True):

    if review.strip():

        cleaned_review = clean_text(review)
        review_vector = vectorizer.transform([cleaned_review])
        prediction = model.predict(review_vector)[0]

        st.session_state.history.append({
            "review": review,
            "sentiment": prediction
        })

        if prediction == "positive":
            st.success("😊 Positive Sentiment Detected!")

        elif prediction == "negative":
            st.error("😞 Negative Sentiment Detected!")

        else:
            st.info("😐 Neutral Sentiment Detected!")

    else:
        st.warning("Please enter a review first.")

st.divider()

# Prediction history
st.subheader("📋 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    # Sentiment chart
    st.subheader("📊 Sentiment Distribution")

    counts = history_df["sentiment"].value_counts()

    fig, ax = plt.subplots()
    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=90
    )
    ax.set_title("Prediction Distribution")

    st.pyplot(fig)
    plt.close(fig)

    if st.button("Clear Prediction History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No predictions yet. Enter a review to get started.")

# Footer
st.divider()
st.caption("Developed using Python, NLP, TF-IDF and Logistic Regression.")
