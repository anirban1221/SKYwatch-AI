"""frames -> simulated telemetry -> frame JPEG saving -> SQLite index -> rules -> alerts"""
import os
import re
import shutil
from datetime import datetime, timedelta

from . import db, vision
from .rules import RuleEngine


def telemetry(start, offset_s, location, latitude=0.0, longitude=0.0, altitude_m=30.0):
    """Simulate telemetry using the supplied patrol metadata and video time."""
    ts = (datetime.fromisoformat(start) + timedelta(seconds=offset_s)).isoformat()
    return {
        "ts": ts,
        "location": location,
        "latitude": latitude,
        "longitude": longitude,
        "altitude_m": altitude_m,
    }


def _safe_name(text):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", text).strip("_") or "clip"


def ingest(
    con,
    engine,
    frames,
    clip,
    start,
    location,
    latitude=0.0,
    longitude=0.0,
    altitude_m=30.0,
    summary="",
    summary_source="",
    stats=None,
    frame_dir=None,
    video_url="",
):
    """Index one clip, optionally save frame JPEGs on disk, and return the alerts it raised."""
    raised = []
    db.delete_clip(con, clip)
    saved_dir = None
    if frame_dir:
        saved_dir = os.path.join(frame_dir, _safe_name(clip))
        if os.path.isdir(saved_dir):
            shutil.rmtree(saved_dir)
        os.makedirs(saved_dir, exist_ok=True)

    sorted_frames = sorted(frames, key=lambda f: f["offset_s"])
    for sample_index, frame in enumerate(sorted_frames):
        t = telemetry(start, frame["offset_s"], location, latitude, longitude, altitude_m)
        frame_index = frame.get("frame_index", sample_index)
        image_path = ""
        if saved_dir and frame.get("jpeg_bytes"):
            filename = f"frame_{frame_index:05d}_{frame['offset_s']}s.jpg"
            disk_path = os.path.join(saved_dir, filename)
            with open(disk_path, "wb") as fp:
                fp.write(frame["jpeg_bytes"])
            image_path = f"{_safe_name(clip)}/{filename}"

        frame_id = db.add_frame(
            con,
            clip,
            frame_index,
            t["ts"],
            location,
            t["latitude"],
            t["longitude"],
            t["altitude_m"],
            frame["description"],
            offset_s=frame.get("offset_s", 0.0),
            motion_score=frame.get("motion_score", 0.0),
            image_path=image_path,
        )

        objects_text = " ".join(
            f"{d.get('colour', '')} {d['label']} {d.get('activity', '')}".strip()
            for d in frame.get("detections", [])
        )
        db.index_frame_fts(con, frame_id, location, frame["description"], objects_text)

        for det in frame.get("detections", []):
            db.add_detection(
                con,
                frame_id,
                det["entity"],
                det["type"],
                det.get("colour", ""),
                det["label"],
                det.get("activity", "present"),
            )
            for rule, severity, message, recommendation in engine.check(t["ts"], location, det):
                con.execute(
                    "INSERT INTO alerts(frame_id, rule, severity, message, recommendation) VALUES(?,?,?,?,?)",
                    (frame_id, rule, severity, message, recommendation),
                )
                raised.append({
                    "rule": rule,
                    "severity": severity,
                    "message": message,
                    "recommendation": recommendation,
                    "image_path": image_path,
                })

    stats = stats or {
        "frames_total": len(sorted_frames),
        "frames_kept": len(sorted_frames),
        "frames_skipped": 0,
    }
    clip_summary = summary or vision.summarize_frames(sorted_frames, location)
    db.save_clip_summary(
        con,
        clip,
        location,
        clip_summary,
        summary_source=summary_source,
        frames_total=stats.get("frames_total", len(sorted_frames)),
        frames_kept=stats.get("frames_kept", len(sorted_frames)),
        frames_skipped=stats.get("frames_skipped", 0),
        video_url=video_url,
    )
    con.commit()
    return raised
