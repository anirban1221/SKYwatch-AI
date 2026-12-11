# SKYwatch — Drone Security Analyst Agent

A FlytBase-inspired **Autonomous Site Watch** prototype that processes drone patrol video and simulated telemetry, breaks footage into motion-filtered keyframes, indexes every frame in SQLite (with FTS5 full-text search), raises rule-based security alerts with actionable recommendations, generates a one-sentence AI scene summary, and answers follow-up questions over the patrol log.

---

## Feature Spec

* **Value:** Gives a property owner or security operator one unified console to review what an autonomous docked drone saw, when and where it happened, which events require immediate attention, and ask follow-up questions without scrubbing hours of raw video.
* **Core Capabilities:**
  1. **Frame-by-Frame Extraction & Indexing:** Samples uploaded clips (`.mp4`, `.mov`, `.avi`), skips redundant static frames via motion-difference filtering, saves `.jpg` keyframes, and indexes timestamps, locations, altitudes, detections, and descriptions in SQLite + FTS5.
  2. **Security Rules & Recommendations:** Detects night-time human presence, loitering (filtering out passing movement), restricted-zone entry, suspicious behavior, and repeat vehicle sightings across clips, attaching recommended operator actions.
  3. **AI Video Summary & Follow-Up Q&A:** Produces a one-sentence scene brief per clip and supports multi-turn tool-calling questions (e.g., *"What objects were in the video?"*, *"Show all truck events"*).

---

## Design & Architecture

```text
  Uploaded Video (.mp4 / .mov / .avi) + Patrol Metadata (zone, altitude, start time)
         │
         ├──► core/media.py (imageio-ffmpeg): fast H.264 stream copy / trim for instant playback
         │
         ▼
  core/vision.py (OpenCV sampling + motion deduplication + uniform VLM cap)
         │
         ├──► Tier 1: Gemini Vision (fast-fail on daily quota)
         ├──► Tier 2: Groq Vision (qwen/qwen3.8-27b, live model fallback)
         └──► Tier 3: Offline OpenCV contour/color detector (zero-downtime fallback)
         │
         ▼
  core/pipeline.py ──► Saves frame .jpgs (data/frames/) + simulated telemetry
         │
         ├──► core/db.py: SQLite (clips, frames, detections, alerts, frames_fts FTS5)
         └──► core/rules.py: Visit memory + alert rules + operator recommendations
         │
         ▼
  api.py (FastAPI) + frontend/ (React + Vite)
         ├──► Video Intelligence + 1-Sentence Summary + Clickable Keyframe Filmstrip
         ├──► Priority Alerts & Recommendations + Frame Lightbox (<dialog>)
         ├──► Searchable Frame-by-Frame Index (Object, Zone, Time Range, FTS5)
         └──► Multi-turn Analyst Chat (core/agent.py: Gemini -> Groq -> Offline Index)
```

### Key Design Decisions
* **Unified Single-Origin Deployment:** FastAPI (`api.py`) serves both the REST/media API (`/api/*`, `/media/*`) and the built React static bundle (`frontend/dist/`), allowing the entire full-stack app to deploy behind a single URL and single port.
* **Resilient 3-Tier Inference Chain:** Free-tier VLM APIs have strict daily request caps (e.g., 20 RPD on Gemini Free Tier). Failing fast on `429` quota errors and falling back across **Gemini -> Groq -> Offline OpenCV/Index** ensures the deployed prototype remains usable under rate limits.
* **Motion Filtering & Frame Capping:** Instead of sending every 30 FPS video frame to a VLM, `extract_frames_with_stats()` samples at a configurable interval (`2s`/`3s`/`5s`), drops static frames below `motion_thresh=0.012`, and caps VLM batches (`max_vlm_frames=20`) for sub-10-second analysis.

---

## Assumptions

* **Simulated Telemetry:** The prototype does not consume a live MAVLink/drone telemetry stream. Timestamps are computed from the user-supplied patrol start clock + frame offset, while zone/position, latitude, longitude, and altitude are supplied as simulated patrol metadata.
* **Appearance-Based Entity Linking:** Matching repeat vehicles or people across frames/clips relies on model-generated labels and entity IDs; these represent likely visual matches rather than verified identities or license-plate recognition.
* **No Custom Model Training:** Uses pretrained vision-language models (Gemini / Groq) and deterministic OpenCV heuristics rather than fine-tuned weights.
* **Dataset (AU-AIR):** Local experiments used aerial traffic/surveillance clips reconstructed from the [AU-AIR](https://github.com/sunw71/auairdataset) frame dataset via `tools/frames_to_videos.py`. Large raw video archives and `.env` secrets are excluded from git via `.gitignore`.

---

## Tools & Stack

| Layer | Technology | Rationale |
| :--- | :--- | :--- |
| **Backend API** | FastAPI + Uvicorn | Async-friendly static serving, clean form/file upload handling, single-port hosting. |
| **Frontend UI** | React 19 + Vite + Lucide Icons | Responsive dark operations console without Streamlit full-page reruns or scroll jumps. |
| **Video & Frames** | `opencv-python-headless` + `imageio-ffmpeg` | Headless cloud compatibility; fast H.264 stream copy/trim (`+faststart`) for browser playback. |
| **Database & Search** | SQLite + FTS5 | Zero-config relational persistence (`data/patrol.db`) + full-text keyword, time-range, and object queries. |
| **Vision & Agent** | `google-genai`, Groq REST (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`), OpenCV fallback | Structured JSON frame extraction, tool-calling Q&A, and automatic quota failover. |
| **Testing** | `pytest` | Deterministic unit and integration checks covering text simulation, `.mp4` frame saving, and provider failover. |

---

## Testing

The test suite in `tests/test_pipeline.py` verifies 10 behaviors (all running offline without external API keys):

1. **Object & time logging:** Vehicles (`"Blue Ford F150"`) logged with color, timestamp, and formatted patrol log lines.
2. **Midnight & night-time rules:** Night presence triggers a single deduplicated high-severity alert with a recommendation.
3. **Daytime visitor baseline:** Daytime walking does not raise false alerts.
4. **Walking vs. loitering separation:** Moving activities (`walking`) do not trigger false loitering alerts.
5. **Dwell-time loitering:** Stationary presence across `>= 15s` raises a `loitering` alert.
6. **Repeat vehicle tracking:** Cross-location vehicle sightings (`Main Gate` -> `Garage`) trigger `repeat_vehicle`.
7. **Time-range & FTS5 queries:** Exact filtering by ISO timestamp and SQLite FTS5 keyword matching.
8. **End-to-end MP4 frame extraction:** Generates a synthetic `.mp4`, verifies static frame deduplication (`frames_skipped >= 1`), confirms `.jpg` thumbnails are saved on disk, and checks summary retrieval.
9. **Gemini quota -> Groq failover:** Simulates a Gemini `429 RESOURCE_EXHAUSTED` failure and verifies automatic failover to Groq vision, summary, and chat.
10. **Invalid Groq model recovery:** Simulates a `404 model_not_found` response and confirms automatic fallback to `qwen/qwen3.8-27b`.

Run all tests locally:

```powershell
python -m pytest -v
```

---

## Run Locally

```powershell
# 1. Install Python dependencies (recommended inside .venv)
pip install -r requirements.txt

# 2. Configure API keys (copy .env.example to core/.env)
#    Set GROQ_API_KEY and/or GEMINI_API_KEY + GEMINI_MODEL

# 3. Build React frontend
npm --prefix frontend install
npm --prefix frontend run build

# 4. Run tests
python -m pytest -v

# 5. Start the app at http://127.0.0.1:8000
uvicorn api:app --host 127.0.0.1 --port 8000
```

---

## Deploying to a Live Public URL (Free, No Docker Required)

Because `frontend/dist/` is a lightweight static bundle (~263 KB) served directly by `api.py`, you can deploy the entire full-stack app on **Render's Free Python Web Service ($0/month, no credit card or Docker required)**.

### Deploy on Render (Recommended — Free Tier)
1. Push this repository to GitHub (including `frontend/dist/`, while `.env`, `core/.env`, `data/`, and `samples/auair/` remain ignored).
2. Sign in to [Render](https://render.com) with GitHub -> **New + -> Web Service** -> select your repository (or **New + -> Blueprint** to auto-read `render.yaml`).
3. Configure the service:
   * **Runtime:** `Python 3`
   * **Instance Type:** `Free` (`$0/month`)
   * **Build Command:** `pip install -r requirements-api.txt` *(excludes Streamlit/PyArrow to stay well inside Render's 512 MB free RAM)*
   * **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
4. Add **Environment Variables** in Render:
   * `GROQ_API_KEY` = your Groq key
   * `LLM_PROVIDER` = `groq` (or `auto`)
   * `GROQ_VISION_MODEL` = `qwen/qwen3.8-27b`
   * `GROQ_CHAT_MODEL` = `openai/gpt-oss-120b`
   * *(Optional)* `GEMINI_API_KEY` and `GEMINI_MODEL`
5. Click **Deploy Web Service**. Render will give you a live `https://<your-app>.onrender.com` URL. *(Note: Render's free tier spins down after 15 minutes of inactivity and takes ~30–60s to wake on the first visit.)*

*(Optional alternative: you can also deploy `frontend/` to **Vercel** for free and run only `api.py` on Render, though keeping both in one Render Web Service avoids CORS and gives you a single URL.)*
# SKYwatch-AI
