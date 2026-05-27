# 🕵️ Fake Product Review Identification

> NLP-based binary classifier to detect fake (computer-generated) vs real (original) product reviews.

---

## 📌 Overview

This project uses Natural Language Processing techniques to identify fake reviews in e-commerce datasets. It covers full text preprocessing (tokenization, stemming, lemmatization), TF-IDF vectorization, and training of 5 classification models. All trained models are saved for future inference or deployment.

---

## 📂 Dataset

| File | Description |
|------|-------------|
| `fake reviews dataset.csv` | Product reviews with `text`, `rating`, `category`, `label` columns |

**Labels:**
- `CG` → Computer-Generated (Fake) → encoded as `0`
- `OR` → Original (Real) → encoded as `1`

---

## 🔄 Pipeline

```
Raw Text  →  Cleaning  →  Tokenization  →  Stopword Analysis
    →  Stemming/Lemmatization Comparison  →  TF-IDF  →  Model Training  →  Evaluation  →  Save
```

---

## 🧹 Text Preprocessing

1. **Lowercasing**, URL/email removal, non-ASCII stripping
2. **Contraction expansion** (`don't` → `do not`, etc.)
3. **Special character removal**, repeated-char normalization
4. **Short review filtering** (min 3 words)
5. **Tokenization** with stopword ratio analysis

### Normalization Strategies Compared

| Strategy | Description |
|---|---|
| **Porter Stemmer** | Fast, aggressive root extraction |
| **Snowball Stemmer** | More accurate than Porter |
| **WordNet Lemmatizer** | Linguistically correct base forms |

Vocabulary size reduction (%) is measured for each strategy across 5,000 samples.

---

## 📊 EDA Highlights

- Fake vs Real review count distribution
- Rating distribution per label
- Text length & word count analysis
- Top 20 content words (fake vs real side-by-side)
- Word clouds
- Stop word ratio distribution
- Content word count boxplot (CG vs OR)

---

## ⚙️ Feature Engineering

- **TF-IDF Vectorizer** on cleaned review text
- Additional numeric features: `rating`, `text_length`, `word_count`
- Features combined using `scipy.sparse.hstack`
- **LabelEncoder** for category column

---

## 🤖 Models

| Model | Library | Notes |
|---|---|---|
| **Logistic Regression** | scikit-learn | Strong linear baseline |
| **Naive Bayes** | scikit-learn (MultinomialNB) | Fast, probabilistic |
| **SVM** | LinearSVC + CalibratedClassifierCV | Probability output enabled |
| **Random Forest** | scikit-learn | Ensemble, 100 trees |
| **XGBoost** | xgboost | Gradient boosting |

### Evaluation per Model
- Accuracy score
- Classification Report (Precision, Recall, F1)
- Confusion Matrix (color-coded per model)
- ROC Curve + AUC score

---

## 📈 Model Comparison

A final bar chart compares all 5 models by accuracy (%). Models are ranked from highest to lowest.

---

## 💾 Saved Artifacts

| File | Description |
|---|---|
| `model_logistic_regression.pkl` | Trained LR model |
| `model_naive_bayes.pkl` | Trained NB model |
| `model_svm.pkl` | Trained SVM model |
| `model_random_forest.pkl` | Trained RF model |
| `model_xgboost.pkl` | Trained XGBoost model |
| `tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer |
| `label_encoder.pkl` | Fitted label encoder |

---

## 🔮 Inference Example

```python
import joblib

tfidf = joblib.load("tfidf_vectorizer.pkl")
model = joblib.load("model_svm.pkl")   # swap with any saved model

review = ["This product is absolutely amazing, best purchase ever!"]
X = tfidf.transform(review)
prediction = model.predict(X)
print("Fake" if prediction[0] == 0 else "Real")
```

---

## 📦 Requirements

```
pandas
numpy
seaborn
matplotlib
wordcloud
nltk
scikit-learn
xgboost
scipy
joblib
```

Install with:
```bash
pip install pandas numpy seaborn matplotlib wordcloud nltk scikit-learn xgboost scipy joblib
python -m nltk.downloader stopwords punkt wordnet omw-1.4
```

---

## 📁 Project Structure

```
fake_review_project/
├── fake reviews dataset.csv
├── model_logistic_regression.pkl
├── model_naive_bayes.pkl
├── model_svm.pkl
├── model_random_forest.pkl
├── model_xgboost.pkl
├── tfidf_vectorizer.pkl
├── label_encoder.pkl
└── FAKE_REVIEW_PROJECT_FINAL.ipynb
```
