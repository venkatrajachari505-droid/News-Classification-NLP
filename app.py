
import streamlit as st
import joblib
import re
import nltk
from pathlib import Path

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="NewsAI | Classification",
    page_icon="📰",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1120, #111c35);
    color: #f1f5f9;
}

.block-container {
    padding-top: 2rem;
    max-width: 1150px;
}

h1, h2, h3 {
    color: #f8fafc;
}

.hero {
    background: linear-gradient(120deg, #172b50, #163d70);
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #294b79;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #cbd5e1;
    font-size: 16px;
}

.section-card {
    background: #17243a;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #2b3c57;
    margin-bottom: 20px;
}

.result-card {
    background: linear-gradient(120deg, #123b54, #164e63);
    padding: 28px;
    border-radius: 16px;
    border: 1px solid #27758b;
    text-align: center;
    margin-top: 20px;
}

.result-card h2 {
    color: #67e8f9;
    font-size: 30px;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #0891b2);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #0e7490);
    color: white;
    border: none;
}

label {
    color: #e2e8f0 !important;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    model = joblib.load(
        BASE_DIR / "models" / "news_classifier.pkl"
    )

    tfidf = joblib.load(
        BASE_DIR / "models" / "tfidf_vectorizer.pkl"
    )

    return model, tfidf


model, tfidf = load_artifacts()


# ---------------- PREPROCESSING ----------------

@st.cache_resource
def load_nltk_resources():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)

    return (
        set(stopwords.words("english")),
        PorterStemmer()
    )


stop_words, stemmer = load_nltk_resources()


def preprocess_text(text):

    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    return " ".join(tokens)


# ---------------- CATEGORIES ----------------

categories = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech"
}


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>📰 NewsAI</h1>
    <p>
        Intelligent News Classification System
        <br>
        Powered by Machine Learning and Multinomial Naive Bayes.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- MODEL INFORMATION ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("ML Algorithm", "MultinomialNB")

with col2:
    st.metric("Test Accuracy", "90.51%")

with col3:
    st.metric("News Categories", "4")


st.divider()


# ---------------- INPUT SECTION ----------------

st.subheader("🔍 Analyze Your News")

st.write(
    "Enter a news headline and description "
    "to identify its category."
)

with st.form("news_form"):

    title = st.text_input(
        "News Headline",
        placeholder="Enter your news headline..."
    )

    description = st.text_area(
        "News Description",
        placeholder="Enter the complete news description...",
        height=150
    )

    predict_button = st.form_submit_button(
        "🚀 Predict News Category"
    )


# ---------------- PREDICTION ----------------

if predict_button:

    if not title.strip() and not description.strip():

        st.warning("Please enter a headline or description.")

    else:

        news = title + " " + description

        cleaned_news = preprocess_text(news)

        if not cleaned_news.strip():

            st.warning("Please enter meaningful news text.")

        else:

            news_vector = tfidf.transform([cleaned_news])

            prediction = model.predict(news_vector)[0]

            predicted_category = categories[prediction]

            probabilities = model.predict_proba(news_vector)[0]

            st.markdown(f"""
            <div class="result-card">
                <p>YOUR PREDICTED CATEGORY</p>
                <h2>{predicted_category}</h2>
                <p>News classification completed successfully.</p>
            </div>
            """, unsafe_allow_html=True)

            st.subheader("📊 Category Confidence Scores")

            for category_id, probability in zip(
                model.classes_, probabilities
            ):

                category_name = categories[category_id]

                st.write(
                    f"**{category_name}** — {probability * 100:.2f}%"
                )

                st.progress(float(probability))


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<div style="text-align:center; color:#94a3b8; padding:20px;">
    <p>NewsAI | Machine Learning Project</p>
    <p>Built with Python • Scikit-learn • Streamlit</p>
</div>
""", unsafe_allow_html=True)
