# AgroPulse AI — Precision Agronomy & Explainable Crop Intelligence Platform

AgroPulse AI is a full-stack **Django 6 + Multi-Model Machine Learning** platform that transforms soil nutrient profiles (`N, P, K, pH`) and climate telemetry (`temperature, humidity, rainfall`) into explainable crop recommendations, soil-amendment prescriptions, batch CSV scoring, and RESTful predictions.

---

## Key Capabilities

### 1. Multi-Model ML & Explainable AI (XAI) Engine
- **8 Leak-Free Pipelines (`crop_app/ml_model.py`)**: Evaluates `Random Forest`, `Extra Trees`, `HistGradientBoosting`, `LightGBM`, `SVM (RBF)`, `Decision Tree`, `KNN (Weighted)`, and `Logistic Regression` with `StandardScaler` pipelines for scale-sensitive families.
- **Stratified Evaluation**: Benchmarked using an 80/20 stratified holdout split (`1,760` train / `440` test) and **5-Fold Stratified Cross-Validation** across **2,200 field profiles** and **22 crops**.
- **Per-Prediction Explainability (`crop_app/ml_engine.py`)**:
  - **Top-5 Class Probabilities** & suitability tiers.
  - **8-Model Consensus Voting** across every trained algorithm family.
  - **Local Soil Z-Score & Interquartile (`p25–p75`) Diagnostics** comparing inputs against empirical crop envelopes, rolled up into a **0–100 Soil Health Score & Grade**.
  - **Automated Fertilizer & pH Prescriptions** (Urea 46-0-0, DAP 18-46-0, MOP 0-0-60, Rhizobium inoculation for legumes, Lime / Gypsum buffering, and irrigation/drainage advisories).

### 2. Interactive Full-Stack Web Modules
- **Precision Crop Studio (`/`)**: Dual-sync range sliders + numeric inputs, 6 regional agro-climatic presets, pipeline switcher, and real-time asynchronous What-If simulation via `/api/v1/predict/`.
- **Agronomic XAI & Print PDF Reports (`/history/<id>/` & `/history/<id>/report/`)**: Radial confidence & soil gauges, Soil vs. Ideal Crop Radar chart, editable plot notes, and print-ready Advisory Certificates.
- **Batch CSV Field Lab (`/batch/`)**: Vectorized multi-plot inference (up to 2,000 plots/run), 1-click 12-plot demo batch, crop allocation analytics, amendment triage flags, and enriched CSV export.
- **Field History & Analytics (`/history/`)**: Persistent SQLite telemetry (`PredictionRecord`, `BatchPredictionJob`), crop mix doughnut & soil score trend charts, search/star filters, and full CSV export.
- **ML Model Observatory (`/models/`)**: Live 5-Fold CV vs. Holdout Accuracy vs. Macro F1 benchmarks, Permutation vs. Gini Feature Importance, interactive 22×22 Confusion Matrix heatmap, and per-class precision/recall metrics.
- **22-Crop Encyclopedia (`/crops/`)**: Statistical agronomic profiles mined from `dataset.csv` paired with botanical metadata and an interactive **Side-by-Side 2-Crop Radar Comparator**.
- **RESTful JSON API v1 & Playground (`/api-docs/`)**: Structured JSON endpoints with live request testing.

---

## Verified ML Benchmark Results (2,200 Samples • 22 Crops)

| Pipeline | Scaling | 5-Fold CV Accuracy | Holdout Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: | :---: |
| **Random Forest** *(Champion)* | Native | **99.59% ± 0.27%** | **99.55%** | **99.55%** |
| **Extra Trees** | Native | 99.32% ± 0.32% | 99.55% | 99.55% |
| **HistGradientBoosting** | Native | 99.18% ± 0.51% | 98.86% | 98.86% |
| **LightGBM** | Native | 99.05% ± 0.27% | 99.09% | 99.08% |
| **SVM (RBF)** | `StandardScaler` | 98.82% ± 0.36% | 98.86% | 98.87% |
| **Decision Tree** | Native | 98.77% ± 0.68% | 97.95% | 97.94% |
| **KNN (Weighted)** | `StandardScaler` | 97.55% ± 0.90% | 98.18% | 98.16% |
| **Logistic Regression** | `StandardScaler` | 97.09% ± 0.22% | 97.27% | 97.25% |

---

## REST API v1 Endpoints

- `GET /api/v1/health/` — Service health, champion pipeline, dataset & crop counts
- `POST /api/v1/predict/` — Real-time single plot XAI inference (`save` flag optional)
- `GET /api/v1/models/` — Benchmark ledger & global feature importances
- `GET /api/v1/crops/` — All 22 empirical crop envelopes
- `GET /api/v1/crops/<name>/` — Single crop agronomic profile
- `GET /api/v1/history/` — Authenticated user's logged plot telemetry

---

## Local Setup & Verification

```bash
pip install -r requirements.txt
python crop_app/ml_model.py
python manage.py migrate
python manage.py test crop_app
python manage.py runserver
```

Visit `http://127.0.0.1:8000/`, explore the public landing page, 22-Crop Encyclopedia, or Model Observatory, or click **Launch Live Demo**.

---

## Deploying Publicly & Publishing on Google Search

AgroPulse AI includes production configuration (`Dockerfile`, `Procfile`, `.env.example`, WhiteNoise static compression, HTTPS/HSTS headers, `robots.txt`, `sitemap.xml`, OpenGraph, and Schema.org `WebApplication` JSON-LD).

1. **Deploy Container (e.g., Google Cloud Run or Render)**:
   - Set environment variables from `.env.example`:
     - `DJANGO_SECRET_KEY` (50+ random chars)
     - `DJANGO_DEBUG=False`
     - `DJANGO_ALLOWED_HOSTS=your-domain.com,your-service.run.app`
     - `CSRF_TRUSTED_ORIGINS=https://your-domain.com,https://your-service.run.app`
     - `DATABASE_URL=postgres://...` (recommended so user history persists across container restarts)
   - Google Cloud Run quick deploy:
     ```bash
     gcloud run deploy agropulse-ai --source . --platform managed --region asia-south1 --allow-unauthenticated
     ```
2. **Submit to Google Search Console**:
   - Copy your HTML meta tag verification token into `GOOGLE_SITE_VERIFICATION` env var.
   - Verify your domain in [Google Search Console](https://search.google.com/search-console) and submit `https://your-domain.com/sitemap.xml`.
