# PhishHunter — URL Spam / Phishing Detection (ML)

PhishHunter is a machine-learning pipeline that classifies URLs as **spam/phishing (1)** or **legitimate (0)** using a combination of:

- **Character-level TF-IDF** features extracted from the URL text
- **Handcrafted numeric URL features** (length, digits, special chars, https, www, IP-in-URL)
- Multiple baseline models + a tuned **Logistic Regression** model used for deployment
- **Explainability** with **SHAP** and **LIME**

> Output artifacts: trained model + vectorizer + scaler (`.joblib`) ready for inference.

---

## What this notebook does

1. Loads `url_spam_classification.csv`
2. Extracts handcrafted URL features:
   - `url_length`, `num_digits`, `num_special`, `https`, `www`, `contains_ip`
3. Runs basic EDA and saves plots:
   - `hist_*.png`, `bar_*.png`
4. Builds TF-IDF (character n-grams 3–4) + scales numeric features
5. Handles class imbalance via **random oversampling** (training set only)
6. Trains + evaluates models (test split only, no validation set):
   - Logistic Regression (with RandomizedSearchCV tuning)
   - Linear SVM
   - Multinomial Naive Bayes (TF-IDF only)
   - Random Forest (numeric features only)
7. Explainability:
   - Logistic Regression numeric-feature importance plot
   - SHAP summary plot (numeric features)
   - LIME HTML explanation (numeric features)
8. Saves deployment artifacts:
   - `model_logreg_best.joblib`
   - `tfidf_vectorizer.joblib`
   - `numeric_scaler.joblib`

---

## Dataset format

The pipeline expects a CSV file named:

- `url_spam_classification.csv`

With **at least** these columns:

- `url` (string): the URL text
- `is_spam` (int/bool): label (0 = legitimate, 1 = spam)

Example:

| url | is_spam |
|---|---|
| https://example.com | 0 |
| http://192.168.0.1/login.php | 1 |

---

## Requirements

Python 3.9+ recommended.

Key libraries:
- `pandas`, `numpy`, `matplotlib`
- `scikit-learn`, `scipy`
- `joblib`
- `shap`
- `lime`

### Install dependencies

```bash
pip install -U pandas numpy matplotlib scikit-learn scipy joblib shap lime
