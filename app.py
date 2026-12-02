
import streamlit as st
import joblib
import re
import os

# Load saved model and vectorizer
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(
    os.path.join(BASE_DIR, "models", "sentiment_model.pkl")
)

tfidf = joblib.load(
    os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
)

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))
    stop_words.discard('not')
    stop_words.discard('no')
    stop_words.discard('nor')

    words = text.split()
    words = [word for word in words if word not in stop_words]

    return ' '.join(words)

# Application interface
st.title("🎬 Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review to predict whether "
    "the sentiment is Positive or Negative."
)

review = st.text_area("Enter your movie review:")

if st.button("Predict Sentiment"):

    if review.strip():

        cleaned_review = clean_text(review)

        review_vector = tfidf.transform([cleaned_review])

        prediction = model.predict(review_vector)[0]

        if prediction == 1:
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")

    else:
        st.warning("Please enter a movie review.")
