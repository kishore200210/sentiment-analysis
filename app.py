

import streamlit as st
import joblib
import re
import pandas as pd



# PAGE CONFIG
st.set_page_config(
    page_title="Review Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

# TEXT CLEANING FUNCTION
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# LOAD MODEL & VECTORIZER
@st.cache_resource
def load_model():
    model = joblib.load("lr_sentiment_model_v2.pkl")
    vectorizer = joblib.load("tfidf_vectorizer_v2.pkl")
    return model, vectorizer

model, vectorizer = load_model()

# TITLE
st.title("💬 Review Sentiment Analysis")
st.write("Enter a review below to predict whether the sentiment is **Positive** or **Negative**.")

st.divider()

# INPUT
user_review = st.text_area(
    "✍️ Enter your review:",
    height=150,
    placeholder="Example: This product is very good and works perfectly"
)

# PREDICTION
if st.button("🔮 Predict Sentiment"):
    if user_review.strip() == "":
        st.warning("⚠️ Please enter some text.")
    elif len(user_review.split()) < 4:
        st.warning("⚠️ Please enter at least 4 words for better prediction.")
    else:
        cleaned_review = clean_text(user_review)
        
# NEGATION HANDLING (RULE-BASED)

        negative_phrases = [
            "not good",
            "not recommended",
            "not worth",
            "not satisfied",
            "not happy",
            "no value",
            "waste of money"
        ]

        for phrase in negative_phrases:
            if phrase in cleaned_review:
                st.subheader("📊 Prediction Result")
                st.write("**Model confidence:** Rule-based override")
                st.error("❌ Predicted Sentiment: **Negative** 😠")
                st.stop()

        review_vector = vectorizer.transform([cleaned_review])

        prediction = model.predict(review_vector)[0]
        confidence = model.predict_proba(review_vector).max()

        st.subheader("📊 Prediction Result")
        st.write(f"**Model confidence:** `{confidence:.2f}`")

        if prediction == "Positive":
            st.success("✅ Predicted Sentiment: **Positive** 😊")
        else:
            st.error("❌ Predicted Sentiment: **Negative** 😠")

st.divider()

# FOOTER
st.caption(
    "📌 Model: Logistic Regression (TF-IDF) | "
    "Version: v2 | "
    "Built for academic & project use"
)
