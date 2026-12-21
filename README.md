# Fake News Detection System

An end-to-end supervised NLP pipeline for binary classification of English news articles (**Real** vs. **Fake**), featuring leakage-resistant text preprocessing, 5-fold cross-validation, hyperparameter tuning, and an offline local web dashboard with real-time word-level explainability.

## Key Results (Untouched Test Set — 12,430 Articles)

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Tuned Linear SVM (`C = 0.5`)** | **96.14%** | **96.35%** | **94.88%** | **95.61%** |
| Baseline Linear SVM (`C = 1.0`) | 96.11% | 96.14% | 95.02% | 95.58% |
| Logistic Regression | 95.29% | 95.83% | 93.43% | 94.61% |
| Random Forest (100 trees, depth 50) | 92.67% | 95.11% | 87.98% | 91.40% |
| Multinomial Naive Bayes | 86.77% | 83.58% | 87.29% | 85.39% |

## Pipeline Highlights
- **Dataset:** [WELFake Dataset](https://zenodo.org/record/4561253) (72,134 raw rows → 62,146 clean articles after removing 597 nulls, 9,337 duplicate texts, and 54 empty entries).
- **Preprocessing & Leakage Prevention:** Stripped `(Reuters)` agency datelines and standalone mentions via regex to prevent shortcut learning, merged `title + text`, removed URLs/symbols/stopwords, and applied WordNet lemmatization (`NLTK`).
- **Feature Engineering:** Stratified 80/20 split (`49,716` train / `12,430` test) with `TfidfVectorizer` (20,000 features, unigrams + bigrams, `sublinear_tf=True`), strictly fitted on `X_train` only.
- **Model Tuning:** 5-fold `GridSearchCV` on `X_train` selected `LinearSVC(C=0.5, loss="squared_hinge")`, reducing overfitting and improving precision.
- **Explainability & Offline Demo:** Serialized with `joblib` (`svm_model.pkl`, `tfidf_vectorizer.pkl`) and served via a local **FastAPI** dashboard (`app_v2.py`) displaying Sigmoid confidence scores and top contributing words/bigrams.

## Run Locally

1. Clone the repository:
   ```bash
   git clone [https://github.com/Abol3ela/fake-news-detection.git](https://github.com/Abol3ela/fake-news-detection.git)
   cd fake-news-detection
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the offline web dashboard:
   ```bash
   python app_v2.py
   ```
   *(Or `uvicorn app_v2:app --reload` depending on your entry point, then open `http://127.0.0.1:8000` in your browser.)*

## Limitations & Future Work
- **Stylometric Shortcuts:** Residual corpus cues such as `via` can still cause false positives on out-of-domain articles.
- **Domain & Temporal Shift:** Trained mainly on 2016–2018 US political news; very short snippets or newer out-of-vocabulary entities reduce confidence.
- **Future Improvements:** Fine-tuning Transformer models (BERT/RoBERTa/DeBERTa), Platt Scaling probability calibration, and RAG-based claim verification.
