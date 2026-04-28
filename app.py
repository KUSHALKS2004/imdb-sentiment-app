import streamlit as st
import pickle
import os
import re
import matplotlib.pyplot as plt
import pandas as pd

# -----------------------------
# SAFE IMPORT WORDCLOUD
# -----------------------------
try:
    from wordcloud import WordCloud
    wordcloud_available = True
except:
    wordcloud_available = False

# -----------------------------
# PREPROCESS
# -----------------------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

# -----------------------------
# LOAD MODEL + VECTORIZER
# -----------------------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# -----------------------------
# SAFE LOAD WORD LISTS
# -----------------------------
def safe_load(file, default):
    if os.path.exists(file) and os.path.getsize(file) > 0:
        try:
            with open(file, "rb") as f:
                return pickle.load(f)
        except:
            return default
    return default

positive_words = safe_load("positive_words.pkl", {"good","great","amazing","excellent","fantastic"})
negative_words = safe_load("negative_words.pkl", {"bad","worst","terrible","boring"})

# -----------------------------
# LOAD CONFUSION MATRIX
# -----------------------------
if os.path.exists("confusion_matrix.pkl"):
    with open("confusion_matrix.pkl", "rb") as f:
        cm = pickle.load(f)
else:
    cm = None

# -----------------------------
# HYBRID MODEL + CONFIDENCE
# -----------------------------
def predict_with_confidence(text):
    text = preprocess(text)

    vec = vectorizer.transform([text])
    prob = model.predict_proba(vec)[0]
    pred = model.predict(vec)[0]

    confidence = max(prob) * 100

    words = text.split()
    pos_score = sum(1 for w in words if w in positive_words)
    neg_score = sum(1 for w in words if w in negative_words)

    if pos_score > neg_score:
        return 1, confidence
    elif neg_score > pos_score:
        return 0, confidence

    return pred, confidence

# -----------------------------
# SESSION STORAGE
# -----------------------------
if "reviews" not in st.session_state:
    st.session_state.reviews = []

# -----------------------------
# DARK MODE
# -----------------------------
dark_mode = st.toggle("🌙 Dark Mode", value=True)

if dark_mode:
    st.markdown("""
    <style>
    body {background-color: #0e1117; color: white;}
    </style>
    """, unsafe_allow_html=True)

# -----------------------------
# TITLE
# -----------------------------
st.markdown("<h1 style='text-align:center;'>🎬 IMDb Sentiment Dashboard</h1>", unsafe_allow_html=True)

# -----------------------------
# TABS
# -----------------------------
tab1, tab2, tab3 = st.tabs(["🔍 Prediction", "📊 Analytics", "📈 Insights"])

# =============================
# 🔍 PREDICTION TAB
# =============================
with tab1:
    review = st.text_area("Enter your review")

    col1, col2 = st.columns(2)

    with col1:
        analyze = st.button("Analyze", use_container_width=True)

    with col2:
        clear = st.button("Clear History", use_container_width=True)

    if clear:
        st.session_state.reviews = []

    if analyze:
        if review.strip() == "":
            st.warning("Enter a review")
        else:
            pred, conf = predict_with_confidence(review)
            result = "Positive 😊" if pred else "Negative 😠"

            st.session_state.reviews.append((review, result, conf))

            if pred:
                st.success(f"Positive ({conf:.2f}%)")
            else:
                st.error(f"Negative ({conf:.2f}%)")

# =============================
# 📊 ANALYTICS TAB
# =============================
with tab2:
    st.subheader("Sentiment Analysis")

    pos = sum(1 for _, r, _ in st.session_state.reviews if "Positive" in r)
    neg = sum(1 for _, r, _ in st.session_state.reviews if "Negative" in r)

    if len(st.session_state.reviews) > 0:
        colA, colB = st.columns(2)

        with colA:
            fig, ax = plt.subplots()
            ax.bar(["Positive", "Negative"], [pos, neg])
            ax.set_title("Sentiment Count")
            st.pyplot(fig)

        with colB:
            fig2, ax2 = plt.subplots()
            ax2.pie([pos, neg], labels=["Positive", "Negative"], autopct='%1.1f%%')
            ax2.set_title("Sentiment Ratio")
            st.pyplot(fig2)

    # CONFUSION MATRIX
    st.subheader("Confusion Matrix")

    if cm is not None:
        fig_cm, ax_cm = plt.subplots()
        ax_cm.imshow(cm)

        for i in range(len(cm)):
            for j in range(len(cm)):
                ax_cm.text(j, i, cm[i][j], ha="center", va="center")

        st.pyplot(fig_cm)
    else:
        st.write("No confusion matrix available")

# =============================
# 📈 INSIGHTS TAB
# =============================
with tab3:
    st.subheader("Word Insights")

    all_text = " ".join([preprocess(r[0]) for r in st.session_state.reviews])

    # WORDCLOUD
    if wordcloud_available and len(all_text.strip()) > 0:
        wc = WordCloud(width=800, height=300, background_color='black').generate(all_text)
        fig_wc, ax_wc = plt.subplots()
        ax_wc.imshow(wc)
        ax_wc.axis("off")
        st.pyplot(fig_wc)
    else:
        st.write("WordCloud not available")

    # TOP WORDS
    st.subheader("Top Words")

    if len(all_text.strip()) > 0:
        words = all_text.split()
        word_freq = pd.Series(words).value_counts().head(10)
        st.bar_chart(word_freq)

# =============================
# EXPORT CSV
# =============================
st.subheader("📥 Export Data")

if len(st.session_state.reviews) > 0:
    df = pd.DataFrame(st.session_state.reviews, columns=["Review", "Result", "Confidence"])
    st.download_button("Download CSV", df.to_csv(index=False), "reviews.csv")
