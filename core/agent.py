"""Follow-up questions: tool-calling analyst over Gemini -> Groq -> offline index fallback."""
import os
import re

from . import db, groq_client
from .gemini import client_with_retries, has_gemini, model_chain

SYSTEM = """You are a property security analyst for FlytBase Site Watch.
Answer only from tool results. If the index does not show it, say so clearly.
Be concise: answer in at most five short bullets or three sentences.
Use only recorded labels, activities, timestamps, zones, and frame numbers.
Do not invent appearance, intent, counts, or details absent from the index.
Do not emit escaped Markdown characters."""


def _object_summary(con):
    clips = db.get_clips(con)
    if not clips:
        return "No analyzed video is in the index yet. Upload a clip first."

    clip = clips[0]
    rows = con.execute(
        """SELECT COALESCE(NULLIF(d.label, ''), d.type, 'object') AS label,
                  COALESCE(d.type, 'object') AS type,
                  COUNT(DISTINCT f.id) AS frame_count,
                  MIN(f.frame_index) AS first_frame, MAX(f.frame_index) AS last_frame,
                  MIN(f.ts) AS first_ts, MAX(f.ts) AS last_ts,
                  GROUP_CONCAT(DISTINCT d.activity) AS activities
           FROM detections d JOIN frames f ON f.id=d.frame_id
           WHERE f.clip=?
           GROUP BY lower(COALESCE(NULLIF(d.label, ''), d.type, 'object')), d.type
           ORDER BY frame_count DESC, label""",
        (clip["clip"],),
    ).fetchall()
    if not rows:
        return f"No labeled objects were recorded for {clip['clip']}. Its indexed frames contain no object detections."

    lines = [f"Objects indexed in {clip['clip']}:"]
    for row in rows[:12]:
        activity = f"; activity: {row['activities']}" if row["activities"] else ""
        lines.append(
            f"- {row['label']} ({row['type']}): {row['frame_count']} sampled frames, "
            f"frames #{row['first_frame']}–#{row['last_frame']}, "
            f"{row['first_ts']} to {row['last_ts']}{activity}."
        )
    lines.append("These are indexed detections, not a count of unique real-world objects.")
    return "\n".join(lines)


def _offline_answer(con, question):
    q = question.lower()
    if any(w in q for w in ("alert", "suspicious", "loiter", "night", "warning")):
        alerts = db.get_alerts(con)
        if not alerts:
            return "No security alerts have been raised in the indexed footage so far."
        lines = [
            f"- [{a['severity'].upper()}] {a['message']} (Recommendation: {a['recommendation']})"
            for a in alerts
        ]
        return "Recorded security alerts:\n" + "\n".join(lines)

    if any(w in q for w in ("summary", "overview", "happened")):
        clips = db.get_clips(con)
        if clips:
            return "\n".join(f"- **{c['clip']}** ({c['location']}): {c['summary']}" for c in clips)

    if "object" in q or "what was in" in q or "what were in" in q:
        return _object_summary(con)

    stop = {"what", "where", "when", "were", "the", "was", "show", "all", "video", "clip", "events", "any"}
    tokens = [t for t in re.findall(r"[a-z0-9]+", q) if len(t) > 2 and t not in stop]
    rows = []
    for tok in tokens:
        rows = db.get_logs(con, obj=tok)
        if rows:
            break
    if not rows:
        rows = db.get_logs(con)
    if not rows:
        return "No frames are indexed yet. Upload and analyze a video clip first."

    lines = [
        f"- {r['log_line']} (Frame #{r['frame_index']}, alt {r['altitude_m']}m)"
        for r in rows[:10]
    ]
    return "Matching indexed frame logs:\n" + "\n".join(lines)


GROQ_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_log",
            "description": "Search indexed frames by object ('truck'), ISO time range, location, or keywords.",
            "parameters": {
                "type": "object",
                "properties": {
                    "obj": {"type": "string"},
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                    "location": {"type": "string"},
                    "query": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_alerts",
            "description": "All security alerts raised so far, including severity and recommendations.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_clip_summaries",
            "description": "One-sentence AI summaries and frame sampling stats for analyzed clips.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def ask(con, question, history=()):
    """Answer follow-up questions with Gemini -> Groq -> deterministic index fallback."""
    if re.search(r"\b(objects?|vehicles?|people|persons?)\b", question.lower()):
        return _object_summary(con)

    def search_log(obj: str = "", start: str = "", end: str = "", location: str = "", query: str = "") -> list[dict]:
        """Search indexed frames by object ('truck'), ISO time range, location, or keywords."""
        return db.get_logs(con, obj or None, start or None, end or None, location or None, query or None)

    def list_alerts() -> list[dict]:
        """All security alerts raised so far, including severity and recommendations."""
        return db.get_alerts(con)

    def get_clip_summaries() -> list[dict]:
        """One-sentence AI summaries and frame sampling stats for analyzed clips."""
        return db.get_clips(con)

    convo = "\n".join(f"{m['role']}: {m['content']}" for m in list(history)[-6:])
    prompt = f"Previous conversation:\n{convo}\n\nFollow-up question: {question}" if convo else question
    provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower()

    if provider != "groq" and has_gemini():
        client, types = client_with_retries(os.environ["GEMINI_API_KEY"])
        for model_name in model_chain():
            try:
                reply = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM,
                        tools=[search_log, list_alerts, get_clip_summaries],
                    ),
                )
                if reply.text:
                    return reply.text
            except Exception:
                pass

    if groq_client.has_groq():
        try:
            answer = groq_client.chat_with_tools(
                SYSTEM,
                prompt,
                GROQ_TOOLS,
                {
                    "search_log": search_log,
                    "list_alerts": list_alerts,
                    "get_clip_summaries": get_clip_summaries,
                },
            )
            if answer:
                return answer
        except Exception:
            pass

    return _offline_answer(con, question)
