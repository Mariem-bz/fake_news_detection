# Fake News Detector

End-to-end, notebook-driven fake news detection pipeline: scrapes BBC (REAL) and The Onion (FAKE), merges with a Kaggle dataset, performs NLP preprocessing and EDA, trains classical ML baselines (TF‑IDF), and includes a Flask web app for inference using Word2Vec + XGBoost, with scaffolding to experiment with transformer models (BERT).

## Features
- **Scraping (REAL):** BBC News headlines and snippets.
- **Scraping (FAKE):** The Onion titles and links.
- **Dataset merge:** Combines Kaggle dataset with scraped data into a unified `news.csv`.
- **EDA:** Class balance, word clouds, top tokens.
- **Preprocessing:** Cleaning, tokenization, lemmatization (spaCy), stopword removal (NLTK).
- **Vectorization & Models:** TF-IDF + classical ML; scaffolding for BERT/transformers.

## Repository Structure
- `Fake_news_detection.ipynb` – Main notebook with scraping, preprocessing, EDA, and modeling steps.
- `README.md` – This file.
- Generated during execution:
  - `fake_news.csv` – Scraped The Onion titles and links.
  - `real_news.csv` – Real news samples (see notes below).
  - `fake_real_news.csv` – Kaggle dataset you provide locally.
  - `news.csv` – Final merged dataset.
 - `Flask interface/` – Flask web app for inference:
   - `app.py` (routes `/` and `/predict`)
   - `templates/index.html` (form with `input_text`)
   - `static/style.css`
   - `model.pkl` (trained classifier)
   - `word2vec_model.bin` (Word2Vec embeddings)

## Prerequisites
- Python 3.9+
- Jupyter (Notebook or Lab)

## Installation
Install required packages:
```bash
pip install -U \
  requests beautifulsoup4 pandas numpy nltk textblob pyspellchecker langdetect \
  scikit-learn transformers torch flask spacy wordcloud seaborn matplotlib \
  xgboost lightgbm gensim joblib
```

Download language resources (first run inside Python/Notebook):
```python
import nltk, spacy
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

# spaCy model
!python -m spacy download en_core_web_sm
```

## Data Preparation
1. **Scrape REAL (BBC News)**
   - The notebook fetches BBC News page and parses article containers to extract:
     - `title`, `description`, optional `date`, `tags`.
   - You may export this as `real_news.csv` with columns aligned to: `id,title,text,label` where `label` is `REAL`.

2. **Scrape FAKE (The Onion)**
   - The notebook collects recent posts (title, link) into `fake_news.csv`.
   - If training, expand to fetch article content and map to columns `id,title,text,label` with `label` = `FAKE`.

3. **Kaggle dataset**
   - Provide `fake_real_news.csv` (with columns like `Unnamed: 0,title,text,label`). The notebook renames `Unnamed: 0` to `ID`.

4. **Merge**
   - The notebook loads `fake_news.csv`, `real_news.csv`, `fake_real_news.csv`, normalizes column names, concatenates, and saves `news.csv`.

Notes:
- Ensure all three CSVs exist before the merge cell runs.
- If your BBC scraping cell produced `news_data.csv`, rename or adjust the merge cell to read it as `real_news.csv` or update paths accordingly.

## Notebook Workflow
Open the notebook:
```bash
jupyter notebook Fake_news_detection.ipynb
```
Follow the sections in order:
- Scraping (BBC, The Onion)
- Loading Kaggle data
- Combining datasets into `news.csv`
- EDA (counts, word clouds, top tokens)
- Preprocessing:
  - `clean()` removes HTML, URLs, emails, digits, punctuation, extra spaces
  - Tokenization with NLTK
  - Lemmatization with spaCy (`en_core_web_sm`)
  - Stopword removal with NLTK
- Vectorization and modeling (TF-IDF + classical models)
- Advanced: BERT scaffolding (tokenizer/model imports present; training code to be added as needed)

## Flask Web App (in `Flask interface/`)
Run a simple web UI to classify text using the trained model and Word2Vec:

1. **Ensure files exist in `Flask interface/`:**
   - `app.py`
   - `model.pkl`
   - `word2vec_model.bin`
   - `templates/index.html`
   - `static/style.css`

2. **Install dependencies:** Already listed above. Specifically needed: `flask`, `gensim`, `joblib`, `nltk`, `numpy`.

3. **Download NLTK resources (one-time):**
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

4. **Start the server (from the `Flask interface/` folder):**
```bash
python app.py
```

5. **Use the app:**
   - Open the URL printed by Flask (e.g., `http://127.0.0.1:5000/`).
   - Paste text into the form field named `input_text` and submit.
   - The app returns either `Real News` or `Fake News` based on the model prediction.

6. **Endpoints:**
   - `GET /` – Renders the HTML form.
   - `POST /predict` – Accepts form data with `input_text` and returns the classification.

## Common Issues & Fixes
- `ModuleNotFoundError: No module named 'spellchecker'` → `pip install pyspellchecker`
- spaCy model error (`OSError: [E050]`) → `python -m spacy download en_core_web_sm`
- NLTK resources missing → run the `nltk.download(...)` cells shown above.
- HTML structure changes (BBC/The Onion) may break scraping → inspect page with DevTools and update CSS selectors in the notebook.

## Expected Columns
Final merged `news.csv` should contain:
- `ID` – Integer unique id
- `title` – Headline/title
- `text` – Article body or summary
- `label` – `REAL` or `FAKE`

## Training Sketch (classical ML)
- Split: `train_test_split`
- Vectorize: `TfidfVectorizer`
- Models you can try: `LogisticRegression`, `MultinomialNB`, `SVC`, `RandomForestClassifier`, `XGBClassifier`, `LGBMClassifier`
- Metrics: `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `classification_report`, `confusion_matrix`

## API (optional)
The notebook imports Flask; you can later expose a `/predict` endpoint that loads the trained model and vectorizer to classify incoming text.

## License
Specify your license here (e.g., MIT).
