# DISASTER.AI

**Intelligence that saves lives.**  
Agentic AI-Powered Disaster Assessment and Emergency Response System built with Python, Streamlit, Google Gemini, Folium, Plotly, and OpenCV.

---

## Features & Modules

1. **Command Dashboard** — Executive metrics, severity distribution, risk score charts, and recent incident alerts on a clearly labelled **Chennai Synthetic Flood Demonstration Scenario** (works out of the box with zero API keys).
2. **Image & Video Analysis** — Upload disaster images (`jpg`, `png`, `webp`) or drone/ground videos (`mp4`, `avi`, `mov`, `mkv`) with file size and format validation, OpenCV keyframe sampling, UAV EXIF GPS metadata extraction, optional real YOLOv8 object detection (when `ultralytics` is installed), and Google Gemini multimodal analysis.
3. **Five Agentic AI Agents** — Sequential pipeline passing structured JSON payloads between:
   - **Vision Agent** (people, vehicles, buildings, affected regions)
   - **Damage Assessment Agent** (structural & infrastructure state)
   - **Geospatial Agent** (GPS provenance, blocked roads, nearest hospitals & shelters)
   - **Priority Agent** (transparent weighted risk ranking)
   - **Emergency Response Agent** (team, vehicle, supply, and route recommendations)
4. **Interactive Disaster Map** — Folium map with layer filters (affected locations, high-risk zones, detected objects, hospitals, shelters, blocked roads, rescue bases), accessible legend, and Google Maps directions links.
5. **Damage & Priority Assessment** — Transparent risk scoring formula (`45% Damage + 35% Exposure + 20% Road Inaccessibility`) with interactive sensitivity calculator and clear explanations.
6. **Emergency Response Planner** — Rescue allocations, supplies, routes, and **mandatory Human-in-the-Loop approval** before any dispatch is finalized.
7. **Reports & Exports** — Filterable detection logs, **CSV** export, **GeoJSON** export, **SITREP Markdown** report, and optional Firebase Firestore persistence.

---

## Quick Start (Local)

```bash
pip install -r requirements.txt
python -m pytest -v
python -m streamlit run app.py
```

### Optional: Enable Real Google Gemini AI
1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Add your key inside `.env`:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
3. Never commit `.env` or `.streamlit/secrets.toml` to GitHub (both are listed in `.gitignore`).

---

## Deploy to Streamlit Community Cloud (Fastest Public Deployment)

1. Push this repository to a GitHub repository (confirm `.env` and `.streamlit/secrets.toml` are NOT committed).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, choose your repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings → Secrets** and paste:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key_here"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
   *(Optional: leave `GEMINI_API_KEY` blank to deploy in full Chennai Demo Mode.)*
5. Click **Deploy!**

---

## Alternative Deployment: Google Cloud Run

A `Dockerfile` is included for Cloud Run compatibility:

```bash
gcloud run deploy disaster-ai \
  --source . \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars GEMINI_MODEL=gemini-2.5-flash \
  --set-secrets GEMINI_API_KEY=GEMINI_API_KEY:latest
```

---

## Running Automated Tests

```bash
python -m pytest -v
```
