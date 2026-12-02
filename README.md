# 🛡️ OfferShield
**AI-Powered Multilingual Job and Internship Scam Detection & Protection System**
*Detect Smart. Apply Safe. Protect Your Career.*

OfferShield helps students and job seekers check suspicious job offers, internship ads, WhatsApp messages and emails. It combines a **TF-IDF + Logistic Regression** classifier with **transparent rule-based indicators** to give a 0-100 risk score, explains every warning sign, and shows safety advice in **English, Telugu and Hindi**.

> It is a risk indicator, not a verdict. A Low Risk result never proves an employer is genuine, and the app does **not** verify companies with any external service.

## Run in VS Code (exact commands)
Open the `offershield` folder in VS Code, then open **Terminal → New Terminal**:
```bash
python -m venv venv
venv\Scripts\activate            # Windows (PowerShell/CMD)
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python train_model.py            # optional: retrains and saves models/ (a demo model is included)
streamlit run app.py
```
Open http://localhost:8501. In VS Code, choose the `venv` interpreter (Ctrl+Shift+P → *Python: Select Interpreter*).
Tests: `python -m unittest discover -s tests -v` and `python tests/smoke_ui.py` (headless test of all pages × 3 languages + key flows).

## Technology
Python · Streamlit (whole UI) · scikit-learn (TF-IDF, Logistic Regression, evaluation) · SQLite (history, feedback). `pandas`, `numpy`, `joblib` support these; charts use Altair bundled with Streamlit.

## Architecture
```
app.py             routing, sidebar, language selector, crash guards
train_model.py     load -> validate -> split -> train -> evaluate -> save
modules/
  preprocessing.py input sanitising, text cleaning (with negation handling), script detection, PII redaction
  ml_model.py      load model, predict, vocabulary-coverage guard, top contributing terms
  risk_scoring.py  keyword rules (EN/HI/TE + romanized), company-detail checks, score formula, advice
  database.py      SQLite: analyses + feedback
  job_analysis.py · report.py · homepage.py · dashboard.py · history.py
  awareness.py · feedback.py · model_info.py · translations.py · ui.py · demo_data.py
tests/             test_offershield.py (32 unit tests), smoke_ui.py (Streamlit AppTest)
data/              demo_dataset.csv (synthetic), offershield.db (created on first run)
models/            vectorizer.joblib, model.joblib, metrics.json
```

## ML workflow
1. **Data** – `data/fake_job_postings.csv` (EMSCAD) > `data/jobs.csv` (`text,label`; 0 genuine, 1 fraudulent) > synthetic demo data.
2. **Validation** – drop empty rows, check labels, remove duplicate texts (prevents train/test leakage).
3. **Preprocessing** – lower-case; negated payment phrases ("no registration fee", "we do not charge any fee") become one neutral token; emails/URLs/numbers masked.
4. **Split** – stratified 80/20; TF-IDF (1-2 grams) fitted on the **training split only**; Logistic Regression (`class_weight=balanced`); 5-fold CV runs inside a Pipeline.
5. **Evaluation** – accuracy, precision, recall, F1, confusion matrix, plus a **leakage indicator** (% of test sentences also in training). Saved to `models/metrics.json` and shown on the *Model Info* page.
6. **Prediction** – the model is used only for Latin-script text whose words it mostly knows (vocabulary coverage ≥ 45%, ≥ 4 words). Otherwise it is skipped and the report says why.

**Score** = Σ rule weights + round(fraud probability × 30), capped at 100. Critical signs (fee, advance payment, OTP/password request, bank details) force at least High. Low < 30 ≤ Medium < 60 ≤ High. The report lists every contribution.

## Dataset – read this
The bundled `data/demo_dataset.csv` is **synthetic and template-generated**. Its perfect metrics are inflated (about two-thirds of test sentences also appear in training) and say **nothing** about real-world accuracy. For a real model use the public EMSCAD "Real / Fake Job Posting Prediction" dataset (save as `data/fake_job_postings.csv`) or your own labelled `data/jobs.csv`, rerun `python train_model.py`, and quote only the metrics it prints (check recall/F1, since fraud is rare). EMSCAD is English and mostly Western postings, so expect weaker results on Indian WhatsApp-style scams.

## Multilingual support – what is real
- **Translated:** navigation, headings, instructions, warning explanations, results, safety advice (English/Telugu/Hindi). Awareness article text is English; its headings are translated.
- **Detected by keyword rules:** English, Hindi and Telugu phrases plus common romanized (Hinglish/Tenglish) phrases for fees, advance payment, OTP, no-interview and job-guarantee claims. This is keyword matching, not language-understanding AI.
- **ML model:** English only. It is skipped for Telugu/Hindi script, romanized or off-topic text.
- To make the ML itself multilingual you would need labelled Telugu/Hindi scam data and retraining; this project does not claim that.

## Data storage, privacy and feedback
- History and feedback live in `data/offershield.db` and **persist after restarting** (verified by test). Saving history is optional per analysis; "Delete all history" needs a confirmation tick.
- Before saving, 10+ digit sequences (phone, Aadhaar, card numbers) are removed and email names masked. Nothing is sent anywhere.
- Feedback is stored for review/CSV export only. It does **not** retrain the model. To improve it, add reviewed examples to your dataset and rerun `train_model.py`.
- Input is sanitised (control characters removed, max 8,000 characters, email/website format checked) and user text is escaped before display.
- If you deploy online (e.g. Streamlit Cloud) the SQLite file may reset and stored text becomes shared server data – use locally for demos.

## Known limitations
Rules can misfire (e.g. a genuine HR asking for an ID copy at onboarding); negation handling covers common English patterns only; company checks compare only the details typed (free email, email vs website domain, http/shortener/unusual domain ending); probabilities are uncalibrated; the model is only as good as its training data.
