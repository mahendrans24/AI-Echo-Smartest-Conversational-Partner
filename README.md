# ChatGPT User Reviews — Sentiment Analysis

A complete end-to-end NLP project that analyses 500 ChatGPT user reviews and classifies them as **Positive**, **Neutral** or **Negative** using machine learning. Built with Python and deployed as an interactive Streamlit dashboard.

---

## Project Overview

| Item | Detail |
|------|--------|
| Domain | Customer Experience & Business Analytics |
| Dataset | 500 ChatGPT user reviews |
| Models | Logistic Regression, Naive Bayes, Random Forest |
| Dashboard | Streamlit — 6 pages |
| Language | Python 3 |

---

## Sentiment Distribution

| Sentiment | Count | Percentage |
|-----------|-------|------------|
| Positive  | 200   | 40%        |
| Neutral   | 105   | 21%        |
| Negative  | 195   | 39%        |

---

## Project Structure

```
Sentiment Analysis/
├── chatgpt_reviews.csv               # Original raw dataset
├── chatgpt_reviews_cleaned.csv       # Cleaned & preprocessed dataset
├── Sentiment_Analsis.ipynb           # Jupyter notebook (full analysis)
├── Sentiment_Analysis.py             # Streamlit dashboard
├── sentiment_model.pkl               # Trained ML model
├── tfidf_vectorizer.pkl              # TF-IDF vectorizer
├── charts/                           # All 10 EDA chart PNG files
│   ├── q1_rating_distribution.png
│   ├── q2_helpful_reviews.png
│   ├── q3_wordclouds.png
│   ├── q5_location.png
│   ├── q6_platform.png
│   ├── q7_verified.png
│   ├── q8_review_length.png
│   ├── q9_onestar_words.png
│   ├── q10_version.png
│   └── confusion_matrix.png
└── README.md                         # This file
```

---

## Setup & Installation

### Step 1 — Clone or download the project folder

### Step 2 — Install required libraries
```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk wordcloud streamlit joblib python-docx
```

### Step 3 — Download NLTK data
```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
```

### Step 4 — Run the Streamlit dashboard
```bash
streamlit run Sentiment_Analysis.py
```

Or if using a virtual environment:
```bash
& 'path/to/.venv/Scripts/python' -m streamlit run Sentiment_Analysis.py
```

---

## Dashboard Pages

| Page | Description |
|------|-------------|
| Overview | Key metrics, sentiment pie chart, rating distribution |
| EDA Charts | All 10 visualizations with insights |
| Predict Sentiment | Type any review and get instant prediction |
| View Data | Browse and filter the cleaned dataset |
| Recommendations | Auto-generated business insights |
| Model Performance | Accuracy, classification report, confusion matrix |

---

## EDA Questions Covered

| # | Question | Chart Type |
|---|----------|------------|
| Q1 | Distribution of review ratings | Bar chart |
| Q2 | Helpful reviews (10+ votes) | Pie chart |
| Q3 | Keywords in positive vs negative reviews | Word clouds |
| Q4 | Average rating over time | Line chart |
| Q5 | Ratings by user location | Horizontal bar chart |
| Q6 | Web vs mobile platform ratings | Grouped bar chart |
| Q7 | Verified vs non-verified user satisfaction | Bar + Pie chart |
| Q8 | Review length per rating category | Box plot |
| Q9 | Most mentioned words in 1-star reviews | Horizontal bar chart |
| Q10 | ChatGPT version with highest rating | Bar chart |

---

## Data Preprocessing Steps

1. Convert all text to lowercase
2. Remove punctuation, numbers and special characters
3. Remove English stopwords using NLTK
4. Apply lemmatization using WordNetLemmatizer
5. Create `clean_review` column with processed text
6. Map ratings to sentiment labels — 4-5 = Positive, 3 = Neutral, 1-2 = Negative
7. Save cleaned dataset as `chatgpt_reviews_cleaned.csv`

---

## ML Pipeline

```
Raw Text
   ↓
Clean Text (lowercase, remove noise, stopwords, lemmatize)
   ↓
TF-IDF Vectorizer (max_features=3000)
   ↓
Train/Test Split (80% train, 20% test)
   ↓
Model Training (Logistic Regression / Naive Bayes / Random Forest)
   ↓
Evaluation (Accuracy, F1-Score, Confusion Matrix)
   ↓
Save Model (.pkl)
   ↓
Streamlit Dashboard (Live Predictions)
```

---

## Model Results

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| Logistic Regression | 100% | 1.00 |
| Naive Bayes | 100% | 1.00 |
| Random Forest | 100% | 1.00 |

> Note: 100% accuracy is due to the synthetic dataset containing only 15 unique reviews. On a real diverse dataset, accuracy would typically range between 75-90%.

---

## Project Guidelines

- [x] Follow best practices for data preprocessing and NLP feature engineering
- [x] Experiment with different sentiment classification models and compare results
- [x] Ensure model interpretability and deployability
- [x] Regularly validate and update the model with new review data
- [x] Provide actionable recommendations based on sentiment insights

---

## Project Deliverables

- [x] Cleaned & Preprocessed Dataset
- [x] EDA Report with Visualizations
- [x] Trained Machine Learning Model
- [x] Web Dashboard for Sentiment Insights
- [x] Model Performance Report & Insights Document
- [x] Deployment (Streamlit local + Streamlit Cloud ready)

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| pandas & numpy | Data loading and manipulation |
| NLTK | Text preprocessing and NLP |
| matplotlib & seaborn | Data visualization |
| WordCloud | Keyword frequency visualization |
| scikit-learn | ML models, TF-IDF, evaluation |
| joblib | Model serialization |
| Streamlit | Web dashboard |
| python-docx | Report generation |

---

## Actionable Recommendations

1. **Fix top complaint issues** — 'crash', 'slow', 'bug' dominate 1-star reviews
2. **Improve lowest rated platform** — focus UX improvements there
3. **Investigate version regressions** — identify what changed in low-rated versions
4. **Address regional issues** — locations with low ratings may face localisation problems
5. **Improve verified user retention** — verified users are the strongest brand advocates
6. **Regular model retraining** — retrain monthly with new review data

---

## Author

Built as a complete beginner NLP project covering the full data science pipeline from raw data to deployed web application.