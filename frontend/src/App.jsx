import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Cpu,
  MessageSquare,
  RotateCcw,
  Search,
  Send,
  ShieldAlert,
  Sparkles,
  Upload,
} from "lucide-react";

const STARTER_QUESTIONS = [
  "What objects were in the video?",
  "Show all truck events",
  "Summarize all security alerts",
  "What happened near midnight?",
];

function groupFrames(rows) {
  const grouped = new Map();
  for (const row of rows) {
    const frame = grouped.get(row.frame_id);
    if (!frame) {
      grouped.set(row.frame_id, { ...row, eventLines: row.label ? [row.log_line] : [] });
    } else if (row.label && !frame.eventLines.includes(row.log_line)) {
      frame.eventLines.push(row.log_line);
    }
  }
  return [...grouped.values()]
    .map((frame) => ({
      ...frame,
      log_line: frame.eventLines.length ? frame.eventLines.join(" ") : frame.log_line,
    }))
    .sort((a, b) => a.offset_s - b.offset_s || a.frame_index - b.frame_index);
}

export default function App() {
  const [state, setState] = useState(null);
  const latestClip = state?.clips?.[0] || null;
  const [loading, setLoading] = useState(true);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState("");
  const [videoError, setVideoError] = useState("");
  const [repairingVideo, setRepairingVideo] = useState(false);
  const [notice, setNotice] = useState("");
  const [playbackTime, setPlaybackTime] = useState(0);

  // Mission input state
  const [uploadFile, setUploadFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [maxSeconds, setMaxSeconds] = useState("0");
  const [everySeconds, setEverySeconds] = useState("2");

  const [location, setLocation] = useState("Main Gate");
  const [altitudeM, setAltitudeM] = useState("30");
  const [startDate, setStartDate] = useState("2026-12-09");
  const [startTime, setStartTime] = useState("00:01");

  // Frame index filters
  const [objFilter, setObjFilter] = useState("");
  const [locFilter, setLocFilter] = useState("");
  const [startFilter, setStartFilter] = useState("");
  const [ftsFilter, setFtsFilter] = useState("");
  const [filteredLogs, setFilteredLogs] = useState([]);

  // Follow-up agent chat
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);

  // Frame lightbox dialog
  const [activeFrame, setActiveFrame] = useState(null);
  const dialogRef = useRef(null);
  const videoRef = useRef(null);
  const videoRepairAttempt = useRef("");

  async function refreshState() {
    const res = await fetch("/api/state");
    if (!res.ok) throw new Error("Failed to fetch patrol state");
    const data = await res.json();
    setState(data);
    setFilteredLogs(data.logs || []);
  }

  useEffect(() => {
    refreshState()
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!state) return;
    const params = new URLSearchParams();
    if (latestClip?.clip) params.set("clip", latestClip.clip);
    if (objFilter.trim()) params.set("obj", objFilter.trim());
    if (locFilter.trim()) params.set("location", locFilter.trim());
    if (startFilter.trim()) params.set("start", startFilter.trim());
    if (ftsFilter.trim()) params.set("query", ftsFilter.trim());

    if (![...params.keys()].length) {
      setFilteredLogs(state.logs || []);
      return;
    }
    const timer = setTimeout(async () => {
      try {
        const res = await fetch(`/api/search?${params.toString()}`);
        if (res.ok) {
          const data = await res.json();
          setFilteredLogs(data.logs || []);
        }
      } catch {
        // ignore transient filter error
      }
    }, 180);
    return () => clearTimeout(timer);
  }, [objFilter, locFilter, startFilter, ftsFilter, state, latestClip?.clip]);

  useEffect(() => {
    setPlaybackTime(0);
  }, [latestClip?.clip]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  function handleFileSelected(file) {
    setError("");
    setPlaybackTime(0);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setUploadFile(file || null);
    setPreviewUrl(file ? URL.createObjectURL(file) : "");
  }

  async function handleAnalyze(e) {
    e.preventDefault();
    setError("");
    setNotice("");
    setVideoError("");
    videoRepairAttempt.current = "";
    if (!uploadFile) {
      setError("Choose a video file to analyze.");
      return;
    }
    setAnalyzing(true);
    try {
      const fd = new FormData();
      fd.append("file", uploadFile);
      fd.append("location", location || "Main Gate");
      fd.append("altitude_m", altitudeM || "30");
      fd.append("start_iso", `${startDate}T${startTime}:00`);
      fd.append("max_s", maxSeconds);
      fd.append("every_s", everySeconds);

      const res = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Video analysis failed");
      setState(data);
      setFilteredLogs(data.logs || []);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl("");
      setUploadFile(null);
      setPlaybackTime(0);
      setVideoError("");
      setNotice(data.notice || "");
    } catch (e) {
      setError(e.message);
    } finally {
      setAnalyzing(false);
    }
  }

  async function handleReset() {
    setError("");
    const res = await fetch("/api/reset", { method: "POST" });
    const data = await res.json();
    setState(data);
    setFilteredLogs([]);
    setMessages([]);
    setNotice("");
  }

  async function sendQuestion(text) {
    const q = text.trim();
    if (!q || asking) return;
    const nextHistory = [...messages, { role: "user", content: q }];
    setMessages(nextHistory);
    setQuestion("");
    setAsking(true);
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, history: messages }),
      });
      const data = await res.json();
      const answer = res.ok ? data.answer : `Agent error: ${data.detail || "Request failed"}`;
      setMessages([...nextHistory, { role: "assistant", content: answer }]);
    } catch (e) {
      setMessages([...nextHistory, { role: "assistant", content: `Connection error: ${e.message}` }]);
    } finally {
      setAsking(false);
    }
  }

  function openFrameModal(frame) {
    setActiveFrame(frame);
    dialogRef.current?.showModal();
  }

  function seekToFrame(frame) {
    const offset = Number(frame.offset_s || 0);
    if (videoRef.current) videoRef.current.currentTime = offset;
    setPlaybackTime(offset);
  }

  async function repairVideoPlayback() {
    if (!latestClip || repairingVideo) return;
    if (videoRepairAttempt.current === latestClip.clip) {
      setVideoError("The converted copy still could not be decoded. Please re-upload the original video.");
      return;
    }
    videoRepairAttempt.current = latestClip.clip;
    setRepairingVideo(true);
    setVideoError("Preparing a browser-compatible copy of this saved video...");
    try {
      const res = await fetch("/api/repair-video", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clip: latestClip.clip }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Video repair failed");
      setState(data);
      setFilteredLogs(data.logs || []);
      setVideoError("");
    } catch (e) {
      setVideoError(e.message);
    } finally {
      setRepairingVideo(false);
    }
  }

  const stats = state?.stats || {
    frames_indexed: 0,
    detections: 0,
    alerts: 0,
    clips: 0,
    frames_total: 0,
    frames_skipped: 0,
  };
  const savedFrames = groupFrames(
    (state?.logs || []).filter((row) => !previewUrl && row.clip === latestClip?.clip && row.image_url)
  );
  const reachedFrames = savedFrames.filter((frame) => frame.offset_s <= playbackTime + 0.25);
  const visibleFrames = reachedFrames.slice(-20);
  const currentFrame = reachedFrames[reachedFrames.length - 1] || null;
  const visibleIndexRows = groupFrames(
    filteredLogs.filter(
      (row) => !previewUrl && (!latestClip?.clip || row.clip === latestClip.clip) && row.offset_s <= playbackTime + 0.25
    )
  ).slice(-20);
  const activeVideoSrc = previewUrl || latestClip?.video_url || "";

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-console">
        Skip to console
      </a>

      <div className="container">
        <header className="topbar">
          <div className="brand">
            <span className="brandmark" aria-hidden="true">
              ✳
            </span>
            <div>
              <span className="brand-name">
                <span className="brand-sky">SKY</span>
                <span className="brand-watch">watch</span>
              </span>
              <span className="brand-sub">Autonomous Drone Security · Powered by FlytBase</span>
            </div>
          </div>

          <div className="topbar-actions">
            <span className="status-pill">
              <span
                className={`status-dot ${state?.has_key ? "is-online" : "is-offline"}`}
                aria-hidden="true"
              />
              {state?.has_key ? "MODELS CONNECTED" : "MODELS DISCONNECTED"}
            </span>
            <button type="button" className="btn" onClick={handleReset} disabled={analyzing}>
              <RotateCcw size={14} aria-hidden="true" />
              Reset Session
            </button>
          </div>
        </header>

        <main id="main-console" tabIndex={-1}>
          <section className="hero-grid" aria-label="Mission overview and video ingestion">
            <div className="hero-copy">
              <div>
                <div className="eyebrow">Docked Drone · Frame-by-Frame Security Intelligence</div>
                <h1>Eyes on the entire site.</h1>
                <p>
                  Break aerial patrol footage into motion-filtered frames, sync drone altitude and
                  zone telemetry, index every frame in SQLite, raise real-time alerts, and question
                  the analyst agent.
                </p>
              </div>

              <div className="dock-schematic">
                <div className="dock-specs">
                  <div>
                    <strong>1 frame / 2s</strong>
                    OpenCV Sampling
                  </div>
                  <div>
                    <strong>SQLite + FTS5</strong>
                    Frame Index Store
                  </div>
                  <div>
                    <strong>Rule + VLM</strong>
                    Security Reasoning
                  </div>
                </div>
                <svg
                  aria-hidden="true"
                  width="180"
                  height="74"
                  viewBox="0 0 180 74"
                  fill="none"
                >
                  <polygon
                    points="22,42 90,12 158,42 90,68"
                    stroke="#f26732"
                    strokeOpacity="0.8"
                    strokeWidth="1.4"
                    fill="rgba(242,103,50,0.12)"
                  />
                  <polygon
                    points="46,42 90,22 134,42 90,58"
                    stroke="#f4f1ea"
                    strokeOpacity="0.45"
                    strokeDasharray="3 3"
                  />
                  <circle cx="90" cy="40" r="5" fill="#f26732" />
                </svg>
              </div>
            </div>

            <form className="card" onSubmit={handleAnalyze}>
              <div className="card-head">
                <h2 className="card-title">
                  <Upload size={16} aria-hidden="true" />
                  Patrol Video Ingestion
                </h2>
                <span className="card-kicker">MP4 / MOV / AVI</span>
              </div>

              <div className="form-grid">
                <div className="field field-full">
                  <label htmlFor="video-upload">Upload Video Clip</label>
                  <input
                    id="video-upload"
                    className="input"
                    type="file"
                    accept="video/mp4,video/quicktime,video/x-msvideo,.mp4,.mov,.avi"
                    onChange={(e) => handleFileSelected(e.target.files?.[0] || null)}
                  />
                </div>

                <div className="field">
                  <label htmlFor="window-select">Analyze Window</label>
                  <select
                    id="window-select"
                    className="select"
                    value={maxSeconds}
                    onChange={(e) => setMaxSeconds(e.target.value)}
                  >
                    <option value="0">Full video (recommended)</option>
                    <option value="30">First 30s (fast preview)</option>
                    <option value="60">First 60s</option>
                    <option value="120">First 120s</option>
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="every-select">Sample Every</label>
                  <select
                    id="every-select"
                    className="select"
                    value={everySeconds}
                    onChange={(e) => setEverySeconds(e.target.value)}
                  >
                    <option value="2">Every 2s</option>
                    <option value="3">Every 3s</option>
                    <option value="5">Every 5s</option>
                  </select>
                </div>

                <div className="field">
                  <label htmlFor="zone-input">Zone / Position</label>
                  <input
                    id="zone-input"
                    className="input"
                    value={location}
                    onChange={(e) => setLocation(e.target.value)}
                  />
                </div>

                <div className="field">
                  <label htmlFor="alt-input">Altitude (m)</label>
                  <input
                    id="alt-input"
                    className="input"
                    type="number"
                    min="1"
                    step="1"
                    value={altitudeM}
                    onChange={(e) => setAltitudeM(e.target.value)}
                  />
                </div>

                <div className="field">
                  <label htmlFor="date-input">Patrol Date</label>
                  <input
                    id="date-input"
                    className="input"
                    type="date"
                    value={startDate}
                    onChange={(e) => setStartDate(e.target.value)}
                  />
                </div>

                <div className="field">
                  <label htmlFor="time-input">Start Clock</label>
                  <input
                    id="time-input"
                    className="input"
                    type="time"
                    value={startTime}
                    onChange={(e) => setStartTime(e.target.value)}
                  />
                </div>

                <div className="field field-full">
                  <button type="submit" className="btn btn-primary" disabled={analyzing || loading || !uploadFile}>
                    <Cpu size={15} aria-hidden="true" />
                    {analyzing ? "Breaking Video & Indexing Frames..." : "Analyze & Index Video →"}
                  </button>
                </div>
              </div>

              {!state?.has_key && state?.gemini_error && (
                <div role="status" className="banner-warning">{state.gemini_error}</div>
              )}
              {error && (
                <div role="alert" className="banner-error">
                  {error}
                </div>
              )}
            </form>
          </section>

          <section className="kpi-strip" aria-label="Patrol metrics">
            {stats.clips > 0 && (
              <div className="history-note">
                Analysis history is saved between visits. Use <strong>Reset Session</strong> to clear indexed history and frame thumbnails before a fresh demo.
              </div>
            )}
            <div className="kpi-card">
              <div className="kpi-label">Indexed Frames (SQLite)</div>
              <div className="kpi-value">{stats.frames_indexed}</div>
              <div className="kpi-note">Saved &amp; queryable by time or object</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Object Detections</div>
              <div className="kpi-value">{stats.detections}</div>
              <div className="kpi-note">People, vehicles, and activities</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Security Alerts</div>
              <div className="kpi-value">{stats.alerts}</div>
              <div className="kpi-note">Rule-triggered with recommendations</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Static Frames Skipped</div>
              <div className="kpi-value">{stats.frames_skipped}</div>
              <div className="kpi-note">Motion deduplication for scale</div>
            </div>
          </section>

          <div className="workspace-grid">
            <div className="stack">
              <section className="card" aria-labelledby="video-summary-heading">
                <div className="card-head">
                  <h2 id="video-summary-heading" className="card-title">
                    <Sparkles size={16} aria-hidden="true" />
                    Video Intelligence &amp; AI Summary
                  </h2>
                  <span className="card-kicker">{latestClip ? latestClip.clip : "NO CLIP YET"}</span>
                </div>

                {activeVideoSrc ? (
                  <video
                    ref={videoRef}
                    key={activeVideoSrc}
                    className="video-frame"
                    controls
                    playsInline
                    preload="metadata"
                    src={activeVideoSrc}
                    onTimeUpdate={(event) => setPlaybackTime(event.currentTarget.currentTime)}
                    onSeeked={(event) => setPlaybackTime(event.currentTarget.currentTime)}
                    onError={previewUrl ? undefined : repairVideoPlayback}
                  >
                    Your browser does not support embedded MP4 playback.
                  </video>
                ) : (
                  <div className="empty-box">
                    Upload a drone video to see playback, indexed frames, and its AI summary here.
                  </div>
                )}

                {analyzing && (
                  <div role="status" className="banner-warning" style={{ marginTop: 12 }}>
                    Processing <strong>{uploadFile?.name}</strong>: preparing H.264 stream, sampling
                    keyframes, and generating AI summary...
                  </div>
                )}

                {videoError && <div role={repairingVideo ? "status" : "alert"} className={repairingVideo ? "banner-warning" : "banner-error"}>{videoError}</div>}
                {notice && <div role="status" className="banner-warning">{notice}</div>}
                <div className="summary-callout">
                  <div className="summary-meta">
                    {latestClip?.summary_source || "ONE-SENTENCE VIDEO SUMMARY"}
                  </div>
                  <p className="summary-text">
                    {latestClip?.summary ||
                      "No video summary generated yet. Analyze a clip to summarize visible activity in one sentence."}
                  </p>
                </div>

                {savedFrames.length > 0 && (
                  <>
                    <div className="card-head" style={{ marginTop: 18, marginBottom: 4 }}>
                      <h3 className="card-title" style={{ fontSize: 13 }}>
                        <Camera size={14} aria-hidden="true" />
                        Latest 20 Frames at Playback ({visibleFrames.length}/20)
                      </h3>
                      <span className="card-kicker">CLICK FRAME TO INSPECT</span>
                    </div>
                    <div className="filmstrip">
                      {visibleFrames.map((frame) => (
                        <button
                          key={frame.frame_id}
                          type="button"
                          className={`frame-tile ${frame.frame_id === currentFrame?.frame_id ? "is-current-frame" : ""}`}
                          onClick={() => { seekToFrame(frame); openFrameModal(frame); }}
                        >
                          <img
                            src={frame.image_url}
                            alt={`Frame ${frame.frame_index} at ${frame.location}`}
                          />
                          <div className="frame-tile-meta">
                            <strong>{frame.label || "Clear scene"}</strong>
                            {String(frame.ts).slice(11, 19)} · #{frame.frame_index}
                          </div>
                        </button>
                      ))}
                    </div>
                  </>
                )}
              </section>

              <section className="card" aria-labelledby="frame-index-heading">
                <div className="card-head">
                  <h2 id="frame-index-heading" className="card-title">
                    <Search size={16} aria-hidden="true" />
                    Frame-by-Frame Index &amp; Patrol Logs
                  </h2>
                  <span className="card-kicker">{visibleIndexRows.length} LATEST · {savedFrames.length} TOTAL</span>
                </div>

                <div className="filter-bar">
                  <div className="field">
                    <label htmlFor="obj-filter">Object</label>
                    <input
                      id="obj-filter"
                      className="input"
                      placeholder="truck, Ford, person"
                      value={objFilter}
                      onChange={(e) => setObjFilter(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="loc-filter">Zone</label>
                    <input
                      id="loc-filter"
                      className="input"
                      placeholder="Main Gate, Garage"
                      value={locFilter}
                      onChange={(e) => setLocFilter(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="start-filter">From ISO Time</label>
                    <input
                      id="start-filter"
                      className="input"
                      placeholder="2026-12-09T12:00"
                      value={startFilter}
                      onChange={(e) => setStartFilter(e.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="fts-filter">Full-Text (FTS5)</label>
                    <input
                      id="fts-filter"
                      className="input"
                      placeholder="loitering, blue..."
                      value={ftsFilter}
                      onChange={(e) => setFtsFilter(e.target.value)}
                    />
                  </div>
                </div>

                <div
                  tabIndex={0}
                  role="region"
                  aria-labelledby="frame-index-caption"
                  className="table-wrapper"
                >
                  <table>
                    <caption id="frame-index-caption" className="skip-link">
                      Indexed drone video frames queryable by time, zone, or object
                    </caption>
                    <thead>
                      <tr>
                        <th scope="col">Time</th>
                        <th scope="col">Patrol Log</th>
                        <th scope="col">Zone / Alt</th>
                        <th scope="col">Frame</th>
                        <th scope="col">Snapshot</th>
                      </tr>
                    </thead>
                    <tbody>
                      {visibleIndexRows.length === 0 ? (
                        <tr>
                          <td colSpan={5} style={{ color: "var(--muted)", textAlign: "center" }}>
                            No indexed frame events match the current filter.
                          </td>
                        </tr>
                      ) : (
                        visibleIndexRows.map((row) => (
                          <tr
                            key={row.frame_id}
                            className={row.frame_id === currentFrame?.frame_id ? "is-current-frame" : ""}
                          >
                            <th scope="row">{String(row.ts).replace("T", " ").slice(0, 19)}</th>
                            <td>{row.log_line}</td>
                            <td>
                              {row.location} · {row.altitude_m}m
                            </td>
                            <td>#{row.frame_index}</td>
                            <td>
                              {row.image_url ? (
                                <button
                                  type="button"
                                  className="mini-thumb-btn"
                                  onClick={() => { seekToFrame(row); openFrameModal(row); }}
                                  aria-label={`Inspect frame ${row.frame_index}`}
                                >
                                  <img src={row.image_url} alt={`Frame ${row.frame_index}`} />
                                </button>
                              ) : (
                                "Text sim"
                              )}
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </section>
            </div>

            <aside className="stack" aria-label="Security alerts and analyst Q&A">
              <section className="card" aria-labelledby="alerts-heading">
                <div className="card-head">
                  <h2 id="alerts-heading" className="card-title">
                    <ShieldAlert size={16} aria-hidden="true" />
                    Security Alerts &amp; Recommendations
                  </h2>
                  <span className="card-kicker">{state?.alerts?.length || 0} ACTIVE</span>
                </div>

                {!state?.alerts?.length ? (
                  <div className="empty-box">
                    No security alerts raised yet. Rules monitor night activity, loitering,
                    restricted zones, suspicious actions, and repeat vehicles.
                  </div>
                ) : (
                  <div className="alert-list">
                    {state.alerts.map((a) => {
                      const sev = String(a.severity || "low").toLowerCase();
                      const sevClass =
                        sev === "high" ? "sev-high" : sev === "medium" ? "sev-medium" : "sev-low";
                      return (
                        <article key={a.id} className="alert-card">
                          <div>
                            <span className={`sev-badge ${sevClass}`}>
                              {sev === "high" ? (
                                <AlertTriangle size={11} aria-hidden="true" />
                              ) : (
                                <CheckCircle2 size={11} aria-hidden="true" />
                              )}
                              {sev} · {a.rule}
                            </span>
                            <p className="alert-msg">{a.message}</p>
                            {a.recommendation && (
                              <p className="alert-rec">
                                <strong>Action:</strong> {a.recommendation}
                              </p>
                            )}
                            <div className="alert-meta">
                              {String(a.ts).replace("T", " ").slice(0, 19)} · {a.location} · Frame #
                              {a.frame_index}
                            </div>
                          </div>
                          {a.image_url && (
                            <button
                              type="button"
                              className="mini-thumb-btn"
                              onClick={() => openFrameModal(a)}
                              aria-label={`Inspect alert frame ${a.frame_index}`}
                            >
                              <img
                                className="alert-thumb"
                                src={a.image_url}
                                alt={`Alert frame ${a.frame_index}`}
                              />
                            </button>
                          )}
                        </article>
                      );
                    })}
                  </div>
                )}
              </section>

              <section className="card" aria-labelledby="agent-heading">
                <div className="card-head">
                  <h2 id="agent-heading" className="card-title">
                    <MessageSquare size={16} aria-hidden="true" />
                    Ask the Security Analyst
                  </h2>
                  <span className="card-kicker">FOLLOW-UP Q&amp;A</span>
                </div>

                <div className="starter-row" aria-label="Suggested follow-up questions">
                  {STARTER_QUESTIONS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      className="chip"
                      onClick={() => sendQuestion(q)}
                      disabled={asking}
                    >
                      {q}
                    </button>
                  ))}
                </div>

                <div className="chat-log" aria-live="polite">
                  {messages.length === 0 ? (
                    <div className="empty-box">
                      Ask follow-up questions grounded in the SQLite frame index—e.g.{" "}
                      <em>&ldquo;What objects were in the video?&rdquo;</em> or{" "}
                      <em>&ldquo;Show all truck events&rdquo;</em>.
                    </div>
                  ) : (
                    messages.map((m, idx) => (
                      <div
                        key={idx}
                        className={`chat-bubble ${
                          m.role === "user" ? "chat-user" : "chat-assistant"
                        }`}
                      >
                        {m.content}
                      </div>
                    ))
                  )}
                </div>

                <form
                  className="chat-form"
                  onSubmit={(e) => {
                    e.preventDefault();
                    sendQuestion(question);
                  }}
                >
                  <label htmlFor="agent-question" className="skip-link">
                    Ask a follow-up question
                  </label>
                  <input
                    id="agent-question"
                    className="input"
                    placeholder="Ask about objects, timestamps, or alerts..."
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                  />
                  <button type="submit" className="btn btn-primary" disabled={asking || !question.trim()}>
                    <Send size={14} aria-hidden="true" />
                    Ask
                  </button>
                </form>
              </section>
            </aside>
          </div>
        </main>
      </div>

      <dialog ref={dialogRef} className="frame-dialog" aria-labelledby="modal-frame-title">
        {activeFrame && (
          <div>
            <div className="card-head">
              <h2 id="modal-frame-title" className="card-title">
                Frame #{activeFrame.frame_index} · {activeFrame.location}
              </h2>
              <button
                type="button"
                className="btn"
                onClick={() => dialogRef.current?.close()}
              >
                Close
              </button>
            </div>
            {activeFrame.image_url && (
              <img
                src={activeFrame.image_url}
                alt={`Saved drone frame ${activeFrame.frame_index}`}
                style={{ borderRadius: 10, marginBottom: 12, maxHeight: "55vh", marginInline: "auto" }}
              />
            )}
            <p className="summary-text">{activeFrame.log_line || activeFrame.message}</p>
            {activeFrame.description && (
              <p className="alert-rec" style={{ marginTop: 6 }}>
                {activeFrame.description}
              </p>
            )}
            <div className="alert-meta" style={{ marginTop: 10 }}>
              Timestamp: {activeFrame.ts} · Altitude: {activeFrame.altitude_m}m
            </div>
          </div>
        )}
      </dialog>
    </div>
  );
}
