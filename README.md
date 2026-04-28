# 🎬 IMDb Sentiment Analysis Dashboard (Hybrid NLP Model)

## 📌 Overview

This project performs **sentiment analysis on movie reviews** using a hybrid approach that combines:

* Machine Learning (Logistic Regression with TF-IDF)
* Data-driven word sentiment extraction
* Rule-based sentiment correction

The system is deployed as an **interactive web application using Streamlit**, allowing real-time prediction, visualization, and analysis.

---

## 🚀 Features

### 🔍 Prediction

* Predicts sentiment (Positive / Negative)
* Displays **confidence score (%)**
* Uses hybrid model for improved accuracy

### 📊 Analytics

* Sentiment distribution (Bar chart + Pie chart)
* Confusion matrix visualization
* Model performance insights

### 📈 Insights

* WordCloud from user inputs
* Top frequent words analysis

### 🧠 Intelligence

* Machine Learning model (Logistic Regression)
* TF-IDF with n-grams
* Dataset-driven keyword learning
* Hybrid prediction logic

### 💾 Data Handling

* Stores user inputs (session-based)
* Export results as CSV

---

## 🛠️ Technologies Used

* Python
* Scikit-learn
* Streamlit
* Matplotlib
* Pandas
* WordCloud

---

## 📂 Project Structure

```
aclImdb1/
│
├── app.py
├── model.pkl
├── vectorizer.pkl
├── positive_words.pkl
├── negative_words.pkl
├── confusion_matrix.pkl
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

```bash
git clone https://github.com/KUSHALKS2004/imdb-sentiment-app.git
cd imdb-sentiment-app
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run Application

```bash
streamlit run app.py
```

---

## 🧪 Example Inputs

* "This movie was fantastic!" → Positive 😊
* "Worst movie ever" → Negative 😠

---

## 🧠 Methodology

### 🔹 Data Processing

* Text cleaning (lowercase, punctuation removal)
* Tokenization

### 🔹 Feature Extraction

* TF-IDF (with bigrams)

### 🔹 Model Training

* Logistic Regression (primary model)

### 🔹 Hybrid Approach

* ML prediction + keyword scoring
* Improves performance on unseen words

---

## 📊 Evaluation

* Accuracy-based comparison
* Confusion Matrix visualization
* Real-time user input analysis

---

## 🌐 Deployment

The application can be deployed using:

* Streamlit Cloud

---

## 📌 Future Improvements

* Deep Learning models (LSTM, BERT)
* Aspect-based sentiment analysis
* Enhanced UI/UX
* Online database storage

---

## 👨‍💻 Author

Kushal Ks

---

## 📜 License

This project is for educational purposes.
