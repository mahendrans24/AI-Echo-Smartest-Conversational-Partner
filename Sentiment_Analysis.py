import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import re
import nltk
from wordcloud import WordCloud
from collections import Counter
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# ── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="ChatGPT Sentiment Analysis",
    page_icon="💬",
    layout="wide"
)

# ── Load data and model ─────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv('C:/VIsualStudio/.venv/Sentiment Analysis/chatgpt_reviews_cleaned.csv')

@st.cache_resource
def load_model():
    model = joblib.load('C:/VIsualStudio/.venv/Sentiment Analysis/sentiment_model.pkl')
    tfidf = joblib.load('C:/VIsualStudio/.venv/Sentiment Analysis/tfidf_vectorizer.pkl')
    return model, tfidf

df = load_data()
model, tfidf = load_model()

# ── Clean text function ─────────────────────────────────────
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return ' '.join(words)

# ── Sidebar ─────────────────────────────────────────────────
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/0/04/ChatGPT_logo.svg", width=60)
st.sidebar.title("ChatGPT Reviews")
st.sidebar.markdown("Sentiment Analysis Dashboard")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "Overview",
    "EDA Charts",
    "Predict Sentiment",
    "View Data",
    "Recommendations",
     "Model Performance"
])
st.sidebar.markdown("---")
st.sidebar.markdown("**Total Reviews:** " + str(len(df)))
st.sidebar.markdown("**Unique Reviews:** " + str(df['review'].nunique()))

# ════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ════════════════════════════════════════════════════════════
if page == "Overview":
    st.title("💬 ChatGPT Reviews — Sentiment Analysis")
    st.markdown("An analysis of **500 ChatGPT user reviews** classified as Positive, Neutral or Negative.")
    st.markdown("---")

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Reviews",  len(df))
    col2.metric("Positive",  len(df[df['sentiment'] == 'Positive']), delta="😊")
    col3.metric("Neutral",   len(df[df['sentiment'] == 'Neutral']),  delta="😐")
    col4.metric("Negative",  len(df[df['sentiment'] == 'Negative']), delta="😞")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Sentiment Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = df['sentiment'].value_counts()
        colors = ['#27AE60', '#F1C40F', '#C0392B']
        ax.pie(counts.values, labels=counts.index, colors=colors,
               autopct='%1.1f%%', startangle=90)
        ax.set_title("Positive / Neutral / Negative", fontsize=12)
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Rating Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ['#C0392B', '#E67E22', '#F1C40F', '#27AE60', '#1ABC9C']
        df['rating'].value_counts().sort_index().plot(kind='bar', color=colors, ax=ax)
        ax.set_xlabel("Star Rating")
        ax.set_ylabel("Number of Reviews")
        ax.set_title("1 to 5 Star Ratings", fontsize=12)
        plt.xticks(rotation=0)
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Top Platforms")
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ['#1F5C99', '#1D9E75', '#BA7517']
        df['platform'].value_counts().plot(kind='bar', color=colors, ax=ax)
        ax.set_xlabel("Platform")
        ax.set_ylabel("Number of Reviews")
        plt.xticks(rotation=0)
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Verified vs Non-Verified")
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = df['verified_purchase'].value_counts()
        ax.pie(counts.values, labels=counts.index,
               colors=['#1D9E75', '#CCCCCC'], autopct='%1.1f%%', startangle=90)
        st.pyplot(fig)
        plt.close()

# ════════════════════════════════════════════════════════════
# PAGE 2 — EDA CHARTS
# ════════════════════════════════════════════════════════════
elif page == "EDA Charts":
    st.title("📊 Exploratory Data Analysis")
    st.markdown("---")
    plt.close('all')

    chart = st.selectbox("Select a Chart", [
        "Q1 — Rating Distribution",
        "Q2 — Helpful Reviews",
        "Q3 — Word Clouds (Positive vs Negative)",
        "Q5 — Ratings by Location",
        "Q6 — Platform Comparison",
        "Q7 — Verified vs Non-Verified",
        "Q8 — Review Length per Rating",
        "Q9 — Top Words in 1-Star Reviews",
        "Q10 — Ratings by ChatGPT Version",
        "Feature Importance — Words Driving Sentiment"
    ])

    st.markdown("---")

    if chart == "Q1 — Rating Distribution":
        st.subheader("Distribution of Review Ratings")
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ['#C0392B', '#E67E22', '#F1C40F', '#27AE60', '#1ABC9C']
        bars = ax.bar(df['rating'].value_counts().sort_index().index,
                      df['rating'].value_counts().sort_index().values,
                      color=colors, width=0.6)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1,
                    str(int(bar.get_height())),
                    ha='center', fontsize=11, fontweight='bold')
        ax.set_title("Distribution of Review Ratings", fontsize=14, fontweight='bold')
        ax.set_xlabel("Star Rating")
        ax.set_ylabel("Number of Reviews")
        plt.xticks(rotation=0)
        st.pyplot(fig)
        st.info("Insight: Understand overall sentiment — are users mostly happy or frustrated?")
        plt.close()

    elif chart == "Q2 — Helpful Reviews":
        st.subheader("Helpful Reviews (10+ votes)")
        helpful = df['helpful_votes'] >= 10
        counts = helpful.value_counts()
        labels = ['Not Helpful', 'Helpful (10+ votes)']
        colors = ['#CCCCCC', '#1D9E75']
        explode = (0, 0.05)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.pie(counts.values, labels=labels, colors=colors,
               explode=explode, autopct='%1.1f%%', startangle=90)
        ax.set_title("How Many Reviews Were Marked Helpful?", fontsize=13, fontweight='bold')
        st.pyplot(fig)
        st.info("Insight: See how much value users find in reviews.")
        plt.close()

    elif chart == "Q3 — Word Clouds (Positive vs Negative)":
        st.subheader("Keywords in Positive vs Negative Reviews")
        df['clean_review'] = df['clean_review'].fillna('')
        pos_text = ' '.join(df[df['sentiment'] == 'Positive']['clean_review'])
        neg_text = ' '.join(df[df['sentiment'] == 'Negative']['clean_review'])
        pos_wc = WordCloud(width=600, height=400, background_color='white', colormap='Greens', max_words=100).generate(pos_text)
        neg_wc = WordCloud(width=600, height=400, background_color='white', colormap='Reds',   max_words=100).generate(neg_text)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].imshow(pos_wc)
        axes[0].set_title("Positive Reviews (4-5 Stars)", fontsize=12, fontweight='bold', color='green')
        axes[0].axis('off')
        axes[1].imshow(neg_wc)
        axes[1].set_title("Negative Reviews (1-2 Stars)", fontsize=12, fontweight='bold', color='red')
        axes[1].axis('off')
        plt.suptitle("Positive vs Negative Review Keywords", fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        st.info("Insight: Discover what users love or complain about.")
        plt.close()

    elif chart == "Q5 — Ratings by Location":
        st.subheader("Top 10 Locations by Average Rating")
        loc = df.groupby('location')['rating'].mean().sort_values(ascending=True).tail(10)
        colors = ['#27AE60' if v >= 3.5 else '#C0392B' for v in loc.values]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(loc.index, loc.values, color=colors)
        ax.axvline(x=3.5, color='gray', linestyle='--', alpha=0.5)
        ax.set_title("Top 10 Locations by Average Rating", fontsize=14, fontweight='bold')
        ax.set_xlabel("Average Rating")
        ax.set_xlim(0, 5)
        plt.grid(axis='x', linestyle='--', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        st.info("Insight: Identify regional differences in satisfaction.")
        plt.close()

    elif chart == "Q6 — Platform Comparison":
        st.subheader("Average Rating by Platform")
        plat_avg   = df.groupby('platform')['rating'].mean()
        plat_count = df.groupby('platform')['rating'].count()
        colors = ['#1F5C99', '#1D9E75', '#BA7517']
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(plat_avg.index, plat_avg.values, color=colors, width=0.5)
        for bar, val, cnt in zip(bars, plat_avg.values, plat_count.values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.05,
                    f"{val:.2f}\n({cnt} reviews)",
                    ha='center', fontsize=10)
        ax.set_title("Average Rating by Platform", fontsize=14, fontweight='bold')
        ax.set_xlabel("Platform")
        ax.set_ylabel("Average Rating")
        ax.set_ylim(0, 6)
        plt.xticks(rotation=0)
        plt.grid(axis='y', linestyle='--', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        st.info("Insight: Helps product teams focus improvements.")
        plt.close()

    elif chart == "Q7 — Verified vs Non-Verified":
        st.subheader("Verified vs Non-Verified User Ratings")
        ver_avg   = df.groupby('verified_purchase')['rating'].mean()
        ver_count = df.groupby('verified_purchase')['rating'].count()
        colors = ['#CCCCCC', '#1D9E75']
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        bars = axes[0].bar(ver_avg.index, ver_avg.values, color=colors, width=0.4)
        for bar, val, cnt in zip(bars, ver_avg.values, ver_count.values):
            axes[0].text(bar.get_x() + bar.get_width() / 2,
                         bar.get_height() + 0.05,
                         f"{val:.2f}\n({cnt} reviews)",
                         ha='center', fontsize=10)
        axes[0].set_title("Average Rating", fontsize=12, fontweight='bold')
        axes[0].set_xlabel("Verified Purchase")
        axes[0].set_ylabel("Average Rating")
        axes[0].set_ylim(0, 6)
        axes[0].grid(axis='y', linestyle='--', alpha=0.3)
        axes[1].pie(ver_count.values, labels=ver_count.index,
                    colors=colors, autopct='%1.1f%%', startangle=90)
        axes[1].set_title("Review Count Share", fontsize=12, fontweight='bold')
        plt.suptitle("Verified vs Non-Verified Users", fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        st.info("Insight: Indicates whether loyal/paying users are happier.")
        plt.close()

    elif chart == "Q8 — Review Length per Rating":
        st.subheader("Review Length per Star Rating")
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.boxplot(x='rating', y='review_length', data=df,
                    palette=['#C0392B', '#E67E22', '#F1C40F', '#27AE60', '#1ABC9C'], ax=ax)
        avg_length = df.groupby('rating')['review_length'].mean()
        for i, val in enumerate(avg_length.values):
            ax.text(i, val + 0.3, f"avg:{val:.1f}", ha='center', fontsize=9)
        ax.set_title("Review Length per Star Rating", fontsize=14, fontweight='bold')
        ax.set_xlabel("Star Rating")
        ax.set_ylabel("Review Length (words)")
        plt.grid(axis='y', linestyle='--', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        st.info("Insight: Shows whether people write longer reviews when unhappy or very happy.")
        plt.close()

    elif chart == "Q9 — Top Words in 1-Star Reviews":
        st.subheader("Most Mentioned Words in 1-Star Reviews")
        df['clean_review'] = df['clean_review'].fillna('')
        one_star = ' '.join(df[df['rating'] == 1]['clean_review'])
        words = Counter(one_star.split()).most_common(15)
        words_df = pd.DataFrame(words, columns=['word', 'count']).sort_values('count', ascending=True)
        fig, ax = plt.subplots(figsize=(9, 6))
        bars = ax.barh(words_df['word'], words_df['count'], color='#C0392B')
        for bar in bars:
            ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                    str(int(bar.get_width())), va='center', fontsize=10)
        ax.set_title("Top 15 Most Mentioned Words in 1-Star Reviews", fontsize=14, fontweight='bold')
        ax.set_xlabel("Frequency")
        ax.set_ylabel("Word")
        plt.grid(axis='x', linestyle='--', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        st.info("Insight: Spot recurring issues or complaints.")
        plt.close()

    elif chart == "Q10 — Ratings by ChatGPT Version":
        st.subheader("Average Rating by ChatGPT Version")
        ver_avg   = df.groupby('version')['rating'].mean().sort_values(ascending=False)
        ver_count = df.groupby('version')['rating'].count()
        best = ver_avg.idxmax()
        colors = ['#27AE60' if v == best else '#1F5C99' for v in ver_avg.index]
        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(ver_avg.index, ver_avg.values, color=colors, width=0.5)
        for bar, val, cnt in zip(bars, ver_avg.values, ver_count[ver_avg.index].values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.05,
                    f"{val:.2f}\n({cnt} reviews)",
                    ha='center', fontsize=10)
        ax.set_title("Average Rating by ChatGPT Version", fontsize=14, fontweight='bold')
        ax.set_xlabel("Version")
        ax.set_ylabel("Average Rating")
        ax.set_ylim(0, 6)
        plt.xticks(rotation=0)
        plt.grid(axis='y', linestyle='--', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        st.info(f"Insight: Best version is {best} — highlighted in green.")
        plt.close()

    elif chart == "Feature Importance — Words Driving Sentiment":
        st.subheader("Words That Drive Each Sentiment Class")
        import numpy as np
        feature_names = np.array(tfidf.get_feature_names_out())
        class_labels = model.classes_
        fig, axes = plt.subplots(1, 3, figsize=(16, 6))
        for i, (ax, label) in enumerate(zip(axes, class_labels)):
            coef = model.coef_[i]
            top_indices = np.argsort(coef)[-15:]
            top_words = feature_names[top_indices]
            top_scores = coef[top_indices]
            colors = ['#27AE60' if s > 0 else '#C0392B' for s in top_scores]
            ax.barh(top_words, top_scores, color=colors)
            ax.set_title(f'Top words → {label}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Coefficient Score')
            ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
            ax.grid(axis='x', linestyle='--', alpha=0.3)
        plt.suptitle('Feature Importance — Words Driving Each Sentiment',
                 fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        st.info("Insight: Shows which words push the model towards Positive, Neutral or Negative prediction.")
        plt.close()


# ════════════════════════════════════════════════════════════
# PAGE 3 — PREDICT SENTIMENT
# ════════════════════════════════════════════════════════════
elif page == "Predict Sentiment":
    st.title("🔮 Predict Sentiment")
    st.markdown("Type any review below and the model will predict whether it is **Positive**, **Neutral** or **Negative**.")
    st.markdown("---")

    user_input = st.text_area("Enter a review:", placeholder="e.g. The app is amazing and very easy to use!", height=150)

    if st.button("Predict Sentiment"):
        if user_input.strip() == "":
            st.warning("Please enter a review first!")
        else:
            cleaned    = clean_text(user_input)
            vectorized = tfidf.transform([cleaned])
            prediction = model.predict(vectorized)[0]

            st.markdown("---")
            if prediction == "Positive":
                st.success(f"✅ Sentiment Predicted: **{prediction}**")
                st.balloons()
            elif prediction == "Negative":
                st.error(f"❌ Sentiment Predicted: **{prediction}**")
            else:
                st.warning(f"😐 Sentiment Predicted: **{prediction}**")

            st.markdown("**Your review:**")
            st.write(user_input)
            st.markdown("**After cleaning:**")
            st.write(cleaned)

# ════════════════════════════════════════════════════════════
# PAGE 4 — VIEW DATA
# ════════════════════════════════════════════════════════════
elif page == "View Data":
    st.title("📋 Cleaned Dataset")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows",    len(df))
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Unique Reviews", df['review'].nunique())

    st.markdown("---")

    # Filter by sentiment
    sentiment_filter = st.selectbox("Filter by Sentiment", ["All", "Positive", "Neutral", "Negative"])
    if sentiment_filter != "All":
        filtered_df = df[df['sentiment'] == sentiment_filter]
    else:
        filtered_df = df

    st.write(f"Showing {len(filtered_df)} reviews")
    st.dataframe(filtered_df[['review', 'rating', 'sentiment', 'platform', 'location', 'version', 'verified_purchase']])

elif page == "Recommendations":
    st.title("💡 Actionable Recommendations")
    st.markdown("Auto-generated insights based on your review data.")
    st.markdown("---")

    # 1. Overall sentiment
    pos = len(df[df['sentiment'] == 'Positive'])
    neg = len(df[df['sentiment'] == 'Negative'])
    neu = len(df[df['sentiment'] == 'Neutral'])
    total = len(df)

    st.subheader("1. Overall Sentiment Health")
    if pos / total >= 0.5:
        st.success(f"✅ {pos/total*100:.1f}% of reviews are Positive — users are generally satisfied.")
    else:
        st.error(f"❌ Only {pos/total*100:.1f}% of reviews are Positive — urgent improvements needed.")

    st.markdown("---")

    # 2. Platform recommendation
    st.subheader("2. Platform Performance")
    plat = df.groupby('platform')['rating'].mean().sort_values()
    worst_plat = plat.index[0]
    best_plat  = plat.index[-1]
    st.warning(f"⚠️ **{worst_plat}** has the lowest average rating ({plat[worst_plat]:.2f}) — focus UX improvements here.")
    st.success(f"✅ **{best_plat}** has the highest average rating ({plat[best_plat]:.2f}) — use it as a benchmark.")

    st.markdown("---")

    # 3. Version recommendation
    st.subheader("3. Version Analysis")
    ver = df.groupby('version')['rating'].mean().sort_values()
    worst_ver = ver.index[0]
    best_ver  = ver.index[-1]
    st.warning(f"⚠️ **Version {worst_ver}** has the lowest rating ({ver[worst_ver]:.2f}) — investigate what changed.")
    st.success(f"✅ **Version {best_ver}** has the highest rating ({ver[best_ver]:.2f}) — identify what made it successful.")

    st.markdown("---")

    # 4. Location recommendation
    st.subheader("4. Regional Insights")
    loc = df.groupby('location')['rating'].mean().sort_values()
    worst_loc = loc.index[0]
    best_loc  = loc.index[-1]
    st.warning(f"⚠️ Users from **{worst_loc}** give the lowest ratings ({loc[worst_loc]:.2f}) — check localisation issues.")
    st.success(f"✅ Users from **{best_loc}** give the highest ratings ({loc[best_loc]:.2f}) — study what works there.")

    st.markdown("---")

    # 5. Verified users
    st.subheader("5. Verified vs Non-Verified Users")
    ver_avg = df.groupby('verified_purchase')['rating'].mean()
    if 'Yes' in ver_avg and 'No' in ver_avg:
        if ver_avg['Yes'] > ver_avg['No']:
            st.success(f"✅ Verified users rate higher ({ver_avg['Yes']:.2f}) than non-verified ({ver_avg['No']:.2f}) — loyal users are happier.")
        else:
            st.warning(f"⚠️ Non-verified users rate higher ({ver_avg['No']:.2f}) — verified users may have higher expectations.")

    st.markdown("---")

    # 6. Top complaint words
    st.subheader("6. Top Complaint Keywords")
    df['clean_review'] = df['clean_review'].fillna('')
    one_star = ' '.join(df[df['rating'] == 1]['clean_review'])
    top_complaints = Counter(one_star.split()).most_common(5)
    st.error("Most frequent words in 1-star reviews:")
    for word, count in top_complaints:
        st.markdown(f"- **{word}** — mentioned {count} times")
    st.markdown("**Action:** Address these specific issues in the next product update.")
elif page == "Model Performance":
    st.title("📈 Model Performance Report")
    st.markdown("---")

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np

    # Prepare data
    df['clean_review'] = df['clean_review'].fillna('')
    X = df['clean_review']
    y = df['sentiment']

    tfidf_model = TfidfVectorizer(max_features=3000)
    X_tfidf = tfidf_model.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42
    )

    # Define models
    models = {
        "Logistic Regression" : LogisticRegression(max_iter=1000),
        "Naive Bayes"         : MultinomialNB(),
        "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42)
    }

    # Train and evaluate all models
    results = {}
    for name, m in models.items():
        m.fit(X_train, y_train)
        y_pred = m.predict(X_test)
        results[name] = {
            "accuracy" : accuracy_score(y_test, y_pred),
            "report"   : classification_report(y_test, y_pred, output_dict=True),
            "model"    : m,
            "y_pred"   : y_pred
        }

    # Metric cards
    st.subheader("Accuracy Comparison")
    col1, col2, col3 = st.columns(3)
    col1.metric("Logistic Regression", f"{results['Logistic Regression']['accuracy']*100:.2f}%")
    col2.metric("Naive Bayes",         f"{results['Naive Bayes']['accuracy']*100:.2f}%")
    col3.metric("Random Forest",       f"{results['Random Forest']['accuracy']*100:.2f}%")

    st.markdown("---")

    # Select model to inspect
    selected = st.selectbox("Select model to inspect", list(models.keys()))
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Classification Report")
        report = results[selected]['report']
        report_df = pd.DataFrame(report).transpose().round(2)
        st.dataframe(report_df)

    with col2:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, results[selected]['y_pred'],
                              labels=["Positive", "Neutral", "Negative"])
        fig, ax = plt.subplots(figsize=(6, 4))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=["Positive", "Neutral", "Negative"])
        disp.plot(cmap="Blues", ax=ax)
        plt.title(f"Confusion Matrix — {selected}", fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # Best model recommendation
    best_model = max(results, key=lambda x: results[x]['accuracy'])
    st.success(f"✅ Best performing model: **{best_model}** with accuracy {results[best_model]['accuracy']*100:.2f}%")    