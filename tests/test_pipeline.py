import os
import cv2
import numpy as np

from core import agent, db, pipeline, vision
from core.rules import RuleEngine


def run(frames, location="Main Gate", start="2026-12-09T00:00:00", con=None, engine=None):
    con = con or db.connect()
    engine = engine or RuleEngine()
    parsed = [vision.parse_text(o, t) for o, t in frames]
    return con, pipeline.ingest(con, engine, parsed, "test", start, location)


def rules(alerts):
    return [a["rule"] for a in alerts]


def test_truck_is_logged():
    con, _ = run([(43200, "Blue Ford F150 spotted at garage")])
    logs = db.get_logs(con, obj="Ford")
    assert logs[0]["colour"] == "blue"
    assert "12:00" in logs[0]["log_line"]


def test_person_at_midnight_alerts_once():
    _, alerts = run([(60, "Person at the gate"), (62, "Person at the gate")])
    assert rules(alerts) == ["night_person"]
    assert alerts[0]["recommendation"]


def test_no_alert_for_daytime_visitor():
    _, alerts = run([(43200, "Person walking at the gate")])
    assert alerts == []


def test_walking_does_not_trigger_loitering():
    _, alerts = run([(43200, "Person walking"), (43220, "Person walking")])
    assert "loitering" not in rules(alerts)


def test_loitering():
    _, alerts = run([(43200, "Person standing"), (43220, "Person standing")])
    assert "loitering" in rules(alerts)


def test_repeat_vehicle():
    con, engine = db.connect(), RuleEngine()
    run([(36000, "Blue truck entering")], con=con, engine=engine)
    _, alerts = run([(50400, "Blue truck entering")], con=con, engine=engine)
    assert rules(alerts) == ["repeat_vehicle"]


def test_time_range_and_fts_query():
    con, _ = run([(36000, "White car"), (50400, "Red van")])
    rows = db.search(con, start="2026-12-09T12:00:00")
    assert [r["label"] for r in rows] == ["red van"]
    fts_rows = db.search(con, query="White")
    assert len(fts_rows) == 1


def test_real_mp4_frame_extraction_dedup_and_saving(tmp_path):
    video_path = str(tmp_path / "patrol.mp4")
    fps = 10
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(60):  # 6 seconds
        frame = np.full((240, 320, 3), 80, dtype=np.uint8)
        if i >= 30:  # introduce motion in second half
            x = (i - 30) * 8
            cv2.rectangle(frame, (x, 60), (x + 70, 180), (220, 40, 40), -1)
        writer.write(frame)
    writer.release()

    frames, stats = vision.analyse_video_offline(video_path, "Main Gate", every_s=1, max_s=6)
    assert stats["frames_total"] >= 5
    assert stats["frames_skipped"] >= 1

    con = db.connect()
    engine = RuleEngine()
    frame_dir = str(tmp_path / "saved_frames")
    pipeline.ingest(
        con,
        engine,
        frames,
        "patrol.mp4",
        "2026-12-09T12:00:00",
        "Main Gate",
        frame_dir=frame_dir,
    )
    rows = db.get_logs(con)
    assert len(rows) == stats["frames_kept"]
    assert all(os.path.exists(os.path.join(frame_dir, r["image_path"])) for r in rows)
    assert "Main Gate" in agent.ask(con, "Give me a summary")


def test_groq_fallback_when_gemini_quota_exhausted(tmp_path, monkeypatch):
    video_path = str(tmp_path / "patrol_groq.mp4")
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(30):
        frame = np.full((240, 320, 3), 60, dtype=np.uint8)
        cv2.rectangle(frame, (i * 5, 60), (i * 5 + 60, 160), (200, 120, 40), -1)
        writer.write(frame)
    writer.release()

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")
    monkeypatch.setenv("LLM_PROVIDER", "auto")

    class BrokenModels:
        def generate_content(self, **kwargs):
            raise RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    class BrokenClient:
        models = BrokenModels()

    monkeypatch.setattr(vision, "client_with_retries", lambda key: (BrokenClient(), __import__("google.genai").genai.types))
    monkeypatch.setattr(agent, "client_with_retries", lambda key: (BrokenClient(), __import__("google.genai").genai.types))

    def fake_groq_batch(prompt_text, batch):
        return [
            {
                "frame_index": idx,
                "offset_s": off,
                "description": f"Blue truck moving at gate ({off}s).",
                "detections": [{
                    "entity": "blue_truck_1",
                    "type": "vehicle",
                    "colour": "blue",
                    "label": "blue truck",
                    "activity": "moving",
                }],
            }
            for idx, off, _, _ in batch
        ], "meta-llama/llama-4-scout-17b-16e-instruct"

    monkeypatch.setattr(vision.groq_client, "analyse_batch", fake_groq_batch)
    monkeypatch.setattr(vision.groq_client, "summarize", lambda descs, loc: ("A blue truck passed the Main Gate.", "llama-3.3-70b-versatile"))
    monkeypatch.setattr(agent.groq_client, "chat_with_tools", lambda *a, **kw: "A blue truck was spotted at the Main Gate.")

    frames, stats = vision.analyse_video(video_path, "Main Gate", every_s=1, max_s=3)
    assert frames
    assert stats["analysis_model"] == "meta-llama/llama-4-scout-17b-16e-instruct"
    summary, sum_model = vision.summarize_frames(frames, "Main Gate", return_model=True)
    assert "blue truck" in summary.lower()
    assert sum_model == "groq/llama-3.3-70b-versatile"

    con = db.connect()
    pipeline.ingest(con, RuleEngine(), frames, "patrol_groq.mp4", "2026-12-09T12:00:00", "Main Gate", summary=summary)
    assert "blue truck" in agent.ask(con, "Show all truck events").lower()


def test_groq_auto_recovers_from_invalid_env_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")
    monkeypatch.setenv("GROQ_VISION_MODEL", "meta-llama/Llama-3.1-405B-Instruct")

    calls = []

    def fake_post(payload, timeout=60):
        calls.append(payload["model"])
        if payload["model"] == "meta-llama/Llama-3.1-405B-Instruct":
            raise RuntimeError("Groq HTTP 404: model_not_found")
        return {"choices": [{"message": {"content": '{"frames": [{"frame_index": 0, "offset_s": 0.0, "description": "Car at gate", "detections": []}]}'}}]}

    monkeypatch.setattr(vision.groq_client, "_post_chat", fake_post)
    items, used = vision.groq_client.analyse_batch("prompt", [(0, 0.0, b"jpg", 1.0)])
    assert calls[0] == "meta-llama/Llama-3.1-405B-Instruct"
    assert used == "qwen/qwen3.8-27b"
    assert items[0]["description"] == "Car at gate"
