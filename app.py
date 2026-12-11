import html
import os
import tempfile
from datetime import datetime, time

import streamlit as st
from dotenv import load_dotenv

from core import agent, db, pipeline, vision
from core.rules import RuleEngine

load_dotenv()

SAMPLE = [
    (43200, "Main Gate", "Blue pickup truck at the gate"),
    (50400, "Garage", "Blue pickup truck parking"),
    (86460, "Main Gate", "Person standing at the gate"),
    (86480, "Main Gate", "Person loitering at the gate"),
]

st.set_page_config(page_title="FlytBase | Site Watch", page_icon="◉", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=DM+Serif+Display&display=swap');
:root { --ink:#f3f0e9; --muted:#a5a39e; --surface:#171918; --surface2:#1d201e;
        --line:#303431; --orange:#f26732; --green:#a9c68c; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#101211; color:var(--ink); }
[data-testid="stHeader"] { background:rgba(16,18,17,.92); }
[data-testid="stSidebar"] { background:#171918; border-right:1px solid #303431; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color:var(--ink); }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:var(--muted); }
.block-container { max-width:1500px; padding-top:1.2rem; padding-bottom:3rem; }
.topbar { display:flex; justify-content:space-between; align-items:center; padding:4px 0 20px;
          border-bottom:1px solid var(--line); margin-bottom:28px; }
.brand { display:flex; gap:11px; align-items:center; font-weight:700; letter-spacing:.03em; font-size:17px; }
.brandmark { width:27px; height:27px; border-radius:8px; display:grid; place-items:center;
             background:var(--orange); color:#111; font-weight:900; font-size:16px; }
.brand small { display:block; color:var(--muted); font:10px 'DM Mono',monospace; letter-spacing:.13em; margin-top:2px; }
.topmeta { font:11px 'DM Mono',monospace; color:#b7b5ae; letter-spacing:.09em; }
.hero { display:grid; grid-template-columns:1.35fr .65fr; gap:30px; align-items:end; margin:10px 0 27px; }
.eyebrow { color:var(--orange); font:11px 'DM Mono',monospace; letter-spacing:.16em; text-transform:uppercase; margin-bottom:10px; }
.hero h1 { font:clamp(36px,5vw,68px)/.99 'DM Serif Display',serif; color:var(--ink); margin:0; letter-spacing:-.025em; }
.hero p { color:#b7b5ae; font-size:15px; line-height:1.65; max-width:610px; margin:16px 0 0; }
.hero-status { justify-self:end; display:flex; align-items:center; gap:9px; border:1px solid var(--line); background:var(--surface);
               border-radius:999px; padding:10px 14px; color:#d4d1c9; font:10px 'DM Mono',monospace; letter-spacing:.1em; }
.live-dot { width:8px; height:8px; border-radius:50%; background:var(--green); box-shadow:0 0 12px #a9c68c88; }
.section-label { color:var(--muted); font:10px 'DM Mono',monospace; letter-spacing:.14em; text-transform:uppercase; margin:0 0 12px; }
.metric { background:var(--surface); border:1px solid var(--line); border-radius:12px; padding:17px 19px; min-height:106px; }
.metric-label { color:var(--muted); font:10px 'DM Mono',monospace; letter-spacing:.1em; text-transform:uppercase; }
.metric-value { color:var(--ink); font:32px 'DM Serif Display',serif; margin-top:8px; }
.metric-note { color:#7e827d; font-size:11px; margin-top:2px; }
.panel { background:var(--surface); border:1px solid var(--line); border-radius:14px; padding:20px; height:100%; }
[data-testid="stVerticalBlockBorderWrapper"] { background:var(--surface); border-color:var(--line); border-radius:14px; }
.panel-head { display:flex; align-items:center; justify-content:space-between; gap:10px; margin-bottom:14px; }
.panel-title { color:var(--ink); font-size:14px; font-weight:600; }
.panel-kicker { color:#828780; font:10px 'DM Mono',monospace; letter-spacing:.09em; }
.summary-box { border-left:2px solid var(--orange); padding:3px 0 3px 14px; color:#e7e3db; font-size:14px; line-height:1.65; margin:12px 0 16px; }
.summary-meta { color:#878a84; font:10px 'DM Mono',monospace; letter-spacing:.06em; }
.alert-row { border-top:1px solid var(--line); padding:12px 0; display:grid; grid-template-columns:62px 1fr; gap:10px; }
.severity { font:9px 'DM Mono',monospace; letter-spacing:.08em; text-transform:uppercase; padding-top:3px; }
.sev-high { color:#ff8768; } .sev-medium { color:#f2bd69; } .sev-low { color:#a9c68c; }
.alert-msg { color:#e7e3db; font-size:12px; line-height:1.5; }
.alert-sub { color:#81857f; font:10px 'DM Mono',monospace; margin-top:5px; }
.empty { border:1px dashed #383d39; border-radius:10px; padding:23px; color:#858982; font-size:12px; line-height:1.55; text-align:center; }
.footnote { color:#787c76; font:10px 'DM Mono',monospace; padding-top:12px; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
div[data-testid="stChatMessage"] { background:#1b1e1c; border:1px solid #2e332f; border-radius:12px; }
.stButton>button { border-radius:8px; border:1px solid #454a45; background:#222623; color:#efede7; font-weight:600; }
.stButton>button:hover { border-color:var(--orange); color:#fff; }
.stButton>button[kind="primary"] { background:var(--orange); color:#141414; border:0; }
.stTextInput input, .stNumberInput input, .stDateInput input, .stTimeInput input { background:#1c201d; color:#eee; }
@media (max-width:850px) { .hero {grid-template-columns:1fr;} .hero-status {justify-self:start;} }
</style>
""", unsafe_allow_html=True)

if "con" not in st.session_state:
    st.session_state.con = db.connect()
    st.session_state.engine = RuleEngine()
    st.session_state.done = set()
    st.session_state.chat_history = []
    st.session_state.latest_summary = "No video summary yet. Analyze a clip to create a concise scene brief."
    st.session_state.summary_source = "WAITING FOR VIDEO"
    st.session_state.latest_video = None
    st.session_state.latest_clip = "No clip analyzed"

con = st.session_state.con
engine = st.session_state.engine
has_key = bool(os.environ.get("GEMINI_API_KEY") and os.environ.get("GEMINI_MODEL"))

with st.sidebar:
    st.markdown("### ◉ FLYTBASE **/ SITE WATCH**")
    st.caption("DRONE SECURITY ANALYST · PROTOTYPE")
    st.markdown("---")
    st.markdown("#### PATROL INPUT")
    clip = st.file_uploader("Video clip", type=["mp4", "mov", "avi"], help="The first 30 seconds are analyzed.")
    location = st.text_input("Site / zone", "Main Gate")
    left, right = st.columns(2)
    latitude = left.number_input("Latitude", value=0.0, format="%.6f")
    longitude = right.number_input("Longitude", value=0.0, format="%.6f")
    altitude_m = st.number_input("Altitude · m", min_value=0.0, value=30.0, step=1.0)
    day = st.date_input("Recording date")
    at = st.time_input("Start time", time(0, 1))
    analyze = st.button("Analyze clip  →", type="primary", use_container_width=True,
                        disabled=not (clip and has_key))
    if not has_key:
        st.warning("Add GEMINI_API_KEY and GEMINI_MODEL to .env to enable video analysis and agent chat.")
    st.markdown("---")
    if st.button("Load simulated patrol", use_container_width=True) and "sample" not in st.session_state.done:
        for offset, sample_location, text in SAMPLE:
            pipeline.ingest(con, engine, [vision.parse_text(offset, text)],
                            "simulated-patrol", "2026-12-09T00:00:00", sample_location,
                            0.0, 0.0, 30.0)
        st.session_state.done.add("sample")
        st.session_state.latest_clip = "Simulated patrol"
        st.session_state.latest_summary = (
            "A blue pickup truck was recorded at the Main Gate and later at the Garage; "
            "a person was then observed at the gate near midnight."
        )
        st.session_state.summary_source = "SIMULATED PATROL · RULE-BASED SUMMARY"

if analyze and clip:
    video_bytes = clip.getvalue()
    suffix = os.path.splitext(clip.name)[1]
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name
        known = [dict(row) for row in con.execute("SELECT DISTINCT entity, label FROM detections")]
        frames, stats = vision.analyse_video(tmp_path, location, known)
        summary = ""
        summary_source = "FRAME DESCRIPTION FALLBACK"
        try:
            summary = vision.summarize_frames(frames, location)
            summary_source = "GEMINI SCENE SUMMARY"
        except Exception as summary_error:
            descriptions = [f.get("description", "") for f in frames if f.get("description")]
            summary = " ".join(descriptions[:2]) or "Frames were indexed; no summary was returned."
            st.warning(f"Clip indexed, but summary generation failed: {summary_error}")
        pipeline.ingest(con, engine, frames, clip.name,
                        datetime.combine(day, at).isoformat(), location,
                        latitude, longitude, altitude_m,
                        summary=summary, summary_source=summary_source,
                        stats=stats, frame_dir="data/frames")
        st.session_state.latest_video = video_bytes
        st.session_state.latest_clip = clip.name
        st.session_state.latest_summary = summary
        st.session_state.summary_source = summary_source
        st.success(f"Indexed {len(frames)} analyzed frames from {clip.name}.")
    except Exception as error:
        st.error(f"Video analysis failed: {error}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

frames_count = con.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
detection_count = con.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
alert_count = con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
clip_count = con.execute("SELECT COUNT(DISTINCT clip) FROM frames").fetchone()[0]
latest_alerts = [dict(row) for row in con.execute(
    "SELECT f.ts, f.location, a.severity, a.rule, a.message FROM alerts a "
    "JOIN frames f ON f.id=a.frame_id ORDER BY f.ts DESC LIMIT 5")]

st.markdown("""
<div class="topbar">
  <div class="brand"><span class="brandmark">✳</span><span>flytbase<small>SECURITY OPERATIONS</small></span></div>
  <div class="topmeta">AUTONOMOUS SITE WATCH &nbsp; / &nbsp; CAMPUS DEMO</div>
</div>
<div class="hero">
  <div><div class="eyebrow">DRONE SECURITY ANALYST · FIELD CONSOLE</div>
  <h1>Eyes on the<br>entire site.</h1>
  <p>Video, flight context and security events in one operational view. Review what happened, where it happened, and ask the analyst to look deeper.</p></div>
  <div class="hero-status"><span class="live-dot"></span> PATROL SYSTEM &nbsp;·&nbsp; READY</div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-label">PATROL SNAPSHOT</div>', unsafe_allow_html=True)
metrics = st.columns(4)
for col, label, value, note in zip(
    metrics,
    ["INDEXED FRAMES", "OBJECT EVENTS", "SECURITY ALERTS", "CLIPS IN SESSION"],
    [frames_count, detection_count, alert_count, clip_count],
    ["Timestamped and searchable", "People, vehicles and activity", "Rule-based detections", "Session-only storage"],
):
    col.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

st.write("")
summary_col, alert_col = st.columns([1.18, .82], gap="large")
with summary_col:
    with st.container(border=True):
        st.markdown('<div class="panel-head"><div class="panel-title">Video intelligence</div><div class="panel-kicker">LATEST CLIP</div></div>', unsafe_allow_html=True)
        if st.session_state.latest_video:
            st.video(st.session_state.latest_video)
        else:
            st.markdown('<div class="empty">Your analyzed clip will appear here.<br>Upload a video in Patrol Input to begin.</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="summary-meta">{html.escape(st.session_state.summary_source)} &nbsp; / &nbsp; {html.escape(st.session_state.latest_clip)}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="summary-box">{html.escape(st.session_state.latest_summary)}</div>', unsafe_allow_html=True)

with alert_col:
    with st.container(border=True):
        st.markdown('<div class="panel-head"><div class="panel-title">Priority events</div><div class="panel-kicker">LATEST 5</div></div>', unsafe_allow_html=True)
        if latest_alerts:
            for alert in latest_alerts:
                severity = str(alert["severity"]).lower()
                sev_class = "sev-high" if severity == "high" else "sev-medium" if severity == "medium" else "sev-low"
                timestamp = str(alert["ts"]).replace("T", " ")[:19]
                st.markdown(
                    f'<div class="alert-row"><div class="severity {sev_class}">{html.escape(severity)}</div>'
                    f'<div><div class="alert-msg">{html.escape(alert["message"])}</div>'
                    f'<div class="alert-sub">{html.escape(timestamp)} &nbsp;·&nbsp; {html.escape(alert["location"])} &nbsp;·&nbsp; {html.escape(alert["rule"])}</div></div></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown('<div class="empty">No alerts in this session.<br>Rules raise events for night activity, loitering, restricted zones and suspicious behavior.</div>', unsafe_allow_html=True)

st.write("")
log_col, agent_col = st.columns([1.12, .88], gap="large")
with log_col:
    with st.container(border=True):
        st.markdown('<div class="panel-head"><div class="panel-title">Frame index</div><div class="panel-kicker">SEARCHABLE EVENT LOG</div></div>', unsafe_allow_html=True)
        query = st.text_input("Search objects", placeholder="Try truck, person, blue…", label_visibility="collapsed")
        rows = db.search(con, query or None)
        st.dataframe(rows, use_container_width=True, hide_index=True, height=310,
                     column_config={
                         "ts": st.column_config.TextColumn("Timestamp", width="medium"),
                         "clip": st.column_config.TextColumn("Clip", width="small"),
                         "frame_index": st.column_config.NumberColumn("Source frame", format="%d"),
                         "location": st.column_config.TextColumn("Zone"),
                         "latitude": st.column_config.NumberColumn("Lat", format="%.5f"),
                         "longitude": st.column_config.NumberColumn("Lon", format="%.5f"),
                         "altitude_m": st.column_config.NumberColumn("Alt · m", format="%.1f"),
                         "label": st.column_config.TextColumn("Object"),
                     })
        st.markdown('<div class="footnote">Video is sampled every 2 seconds · stored frame numbers refer to source video positions</div>', unsafe_allow_html=True)

with agent_col:
    with st.container(border=True):
        st.markdown('<div class="panel-head"><div class="panel-title">Ask the analyst</div><div class="panel-kicker">CONTEXT-AWARE ASSISTANT</div></div>', unsafe_allow_html=True)
        st.caption("Ask about objects, timelines or alerts in the indexed patrol context.")
        for message in st.session_state.chat_history[-8:]:
            with st.chat_message(message["role"]):
                st.write(message["content"])
        if has_key:
            question = st.chat_input("What happened near the main gate?")
            if question:
                st.session_state.chat_history.append({"role": "user", "content": question})
                with st.chat_message("user"):
                    st.write(question)
                with st.chat_message("assistant"):
                    with st.spinner("Reviewing the indexed patrol…"):
                        try:
                            answer = agent.ask(con, question)
                        except Exception as error:
                            answer = f"I couldn't complete that query: {error}"
                    st.write(answer)
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
        else:
            st.markdown('<div class="empty">Add your Gemini key and model in <code>.env</code> to ask follow-up questions.</div>', unsafe_allow_html=True)

st.markdown('<div class="footnote">SIMULATED TELEMETRY · SPARSE FRAME SAMPLING · APPEARANCE MATCHES ARE NOT VERIFIED IDENTITIES</div>', unsafe_allow_html=True)
