
import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from pathlib import Path

# Download NLTK stopwords (required for Streamlit Cloud)
nltk.download("stopwords", quiet=True)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"

# Load trained model and vectorizer
model = joblib.load(MODEL_PATH)
tfidf = joblib.load(VECTORIZER_PATH)

# Load English stopwords
stop_words = set(stopwords.words("english"))

# Preserve negative words
stop_words.discard("not")
stop_words.discard("no")
stop_words.discard("nor")


# Text preprocessing function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)


# Streamlit page configuration
st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

# Application title
st.title("🎬 Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review to predict whether the sentiment "
    "is Positive or Negative."
)

# User input
review = st.text_area(
    "Enter your movie review here:",
    placeholder="Type your movie review..."
)

# Prediction button
if st.button("Predict Sentiment"):

    if review.strip():

        cleaned_review = clean_text(review)

        review_vector = tfidf.transform([cleaned_review])

        prediction = model.predict(review_vector)[0]

        if prediction == 1:
            st.success("😊 Positive Review!")
        else:
            st.error("😞 Negative Review!")

    else:
        st.warning("Please enter a movie review first.")
