"""FastAPI backend for FlytBase Site Watch (Drone Security Analyst Agent)."""
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core import agent, db, groq_client, media, pipeline, vision
from core.gemini import has_gemini
from core.rules import RuleEngine

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")
load_dotenv(ROOT_DIR / "core" / ".env")

DATA_DIR = ROOT_DIR / "data"
FRAMES_DIR = DATA_DIR / "frames"
UPLOADS_DIR = DATA_DIR / "uploads"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

DATA_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = str(DATA_DIR / "patrol.db")
con = db.connect(DB_PATH)
engine = RuleEngine()

app = FastAPI(title="FlytBase Site Watch API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/media/frames", StaticFiles(directory=str(FRAMES_DIR)), name="frames")
app.mount("/media/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")


class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []


class RepairVideoRequest(BaseModel):
    clip: str


def _decorate_rows(rows):
    for r in rows:
        img = r.get("image_path") or ""
        r["image_url"] = f"/media/frames/{img}" if img else ""
    return rows


def _build_state():
    clips = db.get_clips(con)
    alerts = _decorate_rows(db.get_alerts(con))
    logs = _decorate_rows(db.get_logs(con))
    frames_count = con.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
    detections_count = con.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
    frames_total = sum(c.get("frames_total", 0) for c in clips)
    frames_skipped = sum(c.get("frames_skipped", 0) for c in clips)
    model = os.environ.get("GEMINI_MODEL", "").strip()
    fallback_model = os.environ.get("GEMINI_FALLBACK_MODEL", "").strip()
    gemini_ok = has_gemini()
    groq_ok = groq_client.has_groq()
    has_key = gemini_ok or groq_ok
    config_error = ""
    if model.startswith("gen-lang-client-") and not groq_ok:
        config_error = "GEMINI_MODEL must be a model ID, not a Google Cloud project ID (or add GROQ_API_KEY)."
    elif not has_key:
        config_error = "No GEMINI_API_KEY or GROQ_API_KEY set — running in offline OpenCV + index fallback mode."
    return {
        "has_key": has_key,
        "has_gemini": gemini_ok,
        "has_groq": groq_ok,
        "model": model or (groq_client.vision_model() if groq_ok else "offline-opencv"),
        "fallback_model": fallback_model or (groq_client.vision_model() if (gemini_ok and groq_ok) else ""),
        "groq_model": groq_client.vision_model() if groq_ok else "",
        "gemini_error": config_error,
        "stats": {
            "frames_indexed": frames_count,
            "detections": detections_count,
            "alerts": len(alerts),
            "clips": len(clips),
            "frames_total": frames_total,
            "frames_skipped": frames_skipped,
        },
        "clips": clips,
        "alerts": alerts,
        "logs": logs,
    }


@app.get("/api/state")
def get_state():
    return _build_state()


@app.get("/api/search")
def search_frames(
    obj: Optional[str] = Query(default=None),
    start: Optional[str] = Query(default=None),
    end: Optional[str] = Query(default=None),
    location: Optional[str] = Query(default=None),
    query: Optional[str] = Query(default=None),
    clip: Optional[str] = Query(default=None),
):
    rows = db.get_logs(
        con,
        obj=obj or None,
        start=start or None,
        end=end or None,
        location=location or None,
        query=query or None,
        clip=clip or None,
    )
    return {"logs": _decorate_rows(rows)}


@app.post("/api/analyze")
def analyze_clip(
    file: UploadFile = File(...),
    location: str = Form(default="Main Gate"),
    latitude: float = Form(default=0.0),
    longitude: float = Form(default=0.0),
    altitude_m: float = Form(default=30.0),
    start_iso: str = Form(default="2026-12-09T12:00:00"),
    every_s: float = Form(default=2.0),
    max_s: float = Form(default=0.0),
):
    tmp_path = None
    video_url = ""
    clip_name = ""
    try:
        clip_name = Path(file.filename or "uploaded_clip.mp4").name
        suffix = Path(clip_name).suffix.lower()
        if suffix not in {".mp4", ".mov", ".avi"}:
            raise HTTPException(status_code=415, detail="Upload an MP4, MOV, or AVI video.")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        target_path = tmp_path

        # Keep the full clip; max_s is only applied when the user explicitly selects a shorter window.
        saved_upload = UPLOADS_DIR / f"{pipeline._safe_name(Path(clip_name).stem)}.mp4"
        media.make_browser_mp4(target_path, saved_upload, max_seconds=max_s)
        video_url = f"/media/uploads/{saved_upload.name}?v={saved_upload.stat().st_mtime_ns}"

        known = [dict(r) for r in con.execute("SELECT DISTINCT entity, label FROM detections")]
        frames, stats = vision.analyse_video(
            target_path,
            location,
            known=known,
            every_s=every_s,
            max_s=max_s,
            motion_thresh=0.0,
            use_gemini=True,
            max_vlm_frames=0,
        )
        notice = stats.get("analysis_warning", "")
        summary, summary_model = vision.summarize_frames(frames, location, return_model=True)
        analysis_model = stats.get("analysis_model", "offline-opencv")
        if summary_model.startswith("groq/"):
            summary_source = f"GROQ VISION | {summary_model.split('/', 1)[1]}"
        elif summary_model == "rule-summary":
            summary_source = "RULE-BASED SCENE SUMMARY"
            notice = (
                f"{notice} AI summary was unavailable, so a rule-based summary is shown. "
                "Check the configured provider/model access and server output."
            ).strip()
        else:
            summary_source = f"GEMINI VISION | {summary_model}"
        primary_model = os.environ.get("GEMINI_MODEL", "").strip()
        if primary_model and analysis_model != primary_model:
            fallback_note = f"Provider used: {analysis_model} (frames), {summary_model} (summary)."
            notice = f"{notice} {fallback_note}".strip()
        pipeline.ingest(
            con,
            engine,
            frames,
            clip_name,
            start_iso,
            location,
            latitude=latitude,
            longitude=longitude,
            altitude_m=altitude_m,
            summary=summary,
            summary_source=summary_source,
            stats=stats,
            frame_dir=str(FRAMES_DIR),
            video_url=video_url,
        )
        result = _build_state()
        result["notice"] = notice
        return result
    except HTTPException:
        raise
    except Exception as exc:
        con.rollback()
        raise HTTPException(status_code=502, detail=f"Video processing failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.post("/api/chat")
def chat_agent(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        answer = agent.ask(con, req.question, history=req.history)
        return {"answer": answer}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/repair-video")
def repair_video(req: RepairVideoRequest):
    row = con.execute("SELECT video_url FROM clips WHERE clip=?", (req.clip,)).fetchone()
    if not row or not row["video_url"]:
        raise HTTPException(status_code=404, detail="No saved video is associated with this clip.")
    source_name = Path(unquote(urlparse(row["video_url"]).path)).name
    source_path = UPLOADS_DIR / source_name
    if not source_path.is_file():
        raise HTTPException(status_code=404, detail="The saved video file is missing. Upload the clip again.")

    browser_copy = source_path.with_name(f"{source_path.stem}.browser.mp4")
    try:
        media.make_browser_mp4(source_path, browser_copy)
        video_url = f"/media/uploads/{browser_copy.name}?v={browser_copy.stat().st_mtime_ns}"
        con.execute("UPDATE clips SET video_url=? WHERE clip=?", (video_url, req.clip))
        con.commit()
        return _build_state()
    except Exception as exc:
        con.rollback()
        raise HTTPException(status_code=502, detail=f"Could not prepare browser-playable video: {exc}") from exc


@app.post("/api/reset")
def reset_session():
    global engine
    db.clear_all(con)
    engine = RuleEngine()
    if FRAMES_DIR.exists():
        shutil.rmtree(FRAMES_DIR, ignore_errors=True)
        FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    return _build_state()


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
