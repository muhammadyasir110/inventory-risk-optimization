# Deployment guide (Streamlit app)

## Licensing constraint (read first)
The Kaggle rules forbid redistributing the competition data. The live SKU simulator needs `../retail-demand-forecasting-xai/data/processed/inventory_forecasts.npz`, which contains Kaggle-derived series-level sales, so they **must not** be uploaded to a public host. A public deployment therefore runs the app in **public mode**: only aggregated tables and figures from `reports/` (committed), with no series-level actuals. Public mode switches on automatically when that file is absent; it can be forced with `IRO_PUBLIC_MODE=1`.

## Option A — Streamlit Community Cloud (free tier; needs the owner's accounts)
1. Push this repository to GitHub (owner action, see the publication checklist).
2. Sign in at share.streamlit.io with the GitHub account and choose *New app* → repository, branch `main`, main file `app/streamlit_app.py`.
3. The app-specific dependencies are in `app/requirements.txt` (no MLflow; the app imports the small `iro` package from this repository).
4. No secrets or environment variables are needed.

Resource estimate: the reports are < 5 MB; memory < 500 MB in public mode. Free-tier apps sleep when idle. No paid plan is needed, and none should be bought without the owner's approval.

## Option B — local (verified)
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py           # full mode if the pipeline has been run locally
IRO_PUBLIC_MODE=1 streamlit run app/streamlit_app.py   # exactly what a public deployment shows
```
Both modes are covered by `tests/test_app_smoke.py` (headless Streamlit AppTest).

## Security notes
The app reads only local files, takes no uploads, makes no network calls and needs no credentials.
