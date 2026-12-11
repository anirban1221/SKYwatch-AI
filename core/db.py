"""Frame-by-frame index in SQLite with FTS5 search, saved frame paths, and clip summaries."""
import re
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS clips(
    id INTEGER PRIMARY KEY,
    clip TEXT UNIQUE,
    location TEXT,
    summary TEXT DEFAULT '',
    summary_source TEXT DEFAULT '',
    frames_total INTEGER DEFAULT 0,
    frames_kept INTEGER DEFAULT 0,
    frames_skipped INTEGER DEFAULT 0,
    video_url TEXT DEFAULT '',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS frames(
    id INTEGER PRIMARY KEY,
    clip TEXT,
    frame_index INTEGER,
    offset_s REAL DEFAULT 0.0,
    ts TEXT,
    location TEXT,
    latitude REAL DEFAULT 0.0,
    longitude REAL DEFAULT 0.0,
    altitude_m REAL DEFAULT 30.0,
    motion_score REAL DEFAULT 0.0,
    image_path TEXT DEFAULT '',
    description TEXT
);
CREATE TABLE IF NOT EXISTS detections(
    id INTEGER PRIMARY KEY,
    frame_id INTEGER REFERENCES frames(id),
    entity TEXT,
    type TEXT,
    colour TEXT,
    label TEXT,
    activity TEXT
);
CREATE TABLE IF NOT EXISTS alerts(
    id INTEGER PRIMARY KEY,
    frame_id INTEGER REFERENCES frames(id),
    rule TEXT,
    severity TEXT,
    message TEXT,
    recommendation TEXT DEFAULT ''
);
CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
    frame_id UNINDEXED,
    location,
    description,
    objects
);
"""

SELECT = """SELECT f.id AS frame_id, f.ts, f.location, f.latitude, f.longitude, f.altitude_m,
f.clip, f.frame_index, f.offset_s, f.motion_score, f.image_path,
d.entity, d.type, d.colour, d.label, d.activity, f.description
FROM frames f LEFT JOIN detections d ON d.frame_id = f.id"""


def connect(path=":memory:"):
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def save_clip_summary(
    con,
    clip,
    location,
    summary,
    summary_source="",
    frames_total=0,
    frames_kept=0,
    frames_skipped=0,
    video_url="",
):
    con.execute(
        """INSERT INTO clips(
            clip, location, summary, summary_source,
            frames_total, frames_kept, frames_skipped, video_url
        ) VALUES(?,?,?,?,?,?,?,?)
        ON CONFLICT(clip) DO UPDATE SET
            location=excluded.location,
            summary=excluded.summary,
            summary_source=excluded.summary_source,
            frames_total=excluded.frames_total,
            frames_kept=excluded.frames_kept,
            frames_skipped=excluded.frames_skipped,
            created_at=strftime('%Y-%m-%d %H:%M:%f','now'),
            video_url=CASE WHEN excluded.video_url != '' THEN excluded.video_url ELSE clips.video_url END""",
        (clip, location, summary, summary_source, frames_total, frames_kept, frames_skipped, video_url),
    )


def add_frame(
    con,
    clip,
    frame_index,
    ts,
    location,
    latitude,
    longitude,
    altitude_m,
    description,
    offset_s=0.0,
    motion_score=0.0,
    image_path="",
):
    cur = con.execute(
        """INSERT INTO frames(
            clip, frame_index, offset_s, ts, location,
            latitude, longitude, altitude_m, motion_score, image_path, description
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
        (
            clip,
            frame_index,
            offset_s,
            ts,
            location,
            latitude,
            longitude,
            altitude_m,
            motion_score,
            image_path,
            description,
        ),
    )
    return cur.lastrowid


def add_detection(con, frame_id, entity, type_, colour, label, activity):
    con.execute(
        "INSERT INTO detections(frame_id, entity, type, colour, label, activity) VALUES(?,?,?,?,?,?)",
        (frame_id, entity, type_, colour, label, activity),
    )


def index_frame_fts(con, frame_id, location, description, objects_text):
    con.execute(
        "INSERT INTO frames_fts(frame_id, location, description, objects) VALUES(?,?,?,?)",
        (frame_id, location, description, objects_text),
    )


def _fts_query(text):
    tokens = re.findall(r"[a-zA-Z0-9]+", text)
    return " ".join(f'"{t}"' for t in tokens)


def search(con, obj=None, start=None, end=None, location=None, query=None, clip=None):
    """Query indexed frames by object word ('truck'), ISO time range, location, or keywords."""
    where, args = [], []
    if obj:
        where.append("(d.label LIKE ? OR d.type LIKE ? OR d.colour LIKE ? OR f.description LIKE ?)")
        args += [f"%{obj}%"] * 4
    if location:
        where.append("f.location LIKE ?")
        args.append(f"%{location}%")
    if clip:
        where.append("f.clip = ?")
        args.append(clip)
    if start:
        where.append("f.ts >= ?")
        args.append(start)
    if end:
        where.append("f.ts <= ?")
        args.append(end)
    if query:
        fts = _fts_query(query)
        if fts:
            where.append("f.id IN (SELECT frame_id FROM frames_fts WHERE frames_fts MATCH ?)")
            args.append(fts)
    sql = SELECT + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY f.ts, f.id"
    return [dict(r) for r in con.execute(sql, args)]


def get_logs(con, obj=None, start=None, end=None, location=None, query=None, clip=None):
    """Return formatted human-readable patrol log entries alongside frame metadata."""
    rows = search(con, obj=obj, start=start, end=end, location=location, query=query, clip=clip)
    for row in rows:
        clock = str(row["ts"])[11:16] if len(str(row["ts"])) >= 16 else str(row["ts"])
        loc = str(row["location"]).lower()
        if row.get("label"):
            label = str(row["label"]).strip()
            pretty_label = label[0].upper() + label[1:] if label else "Object"
            row["log_line"] = f"{pretty_label} spotted at {loc}, {clock}."
        else:
            row["log_line"] = f"Frame captured at {loc}, {clock}: {row['description']}"
    return rows


def get_alerts(con):
    return [
        dict(r)
        for r in con.execute(
            """SELECT a.id, f.id AS frame_id, f.clip, f.frame_index, f.offset_s,
                      f.ts, f.location, f.altitude_m, f.image_path,
                      a.rule, a.severity, a.message, a.recommendation
               FROM alerts a
               JOIN frames f ON f.id = a.frame_id
               ORDER BY f.ts DESC, a.id DESC"""
        )
    ]


def get_clips(con):
    return [dict(r) for r in con.execute("SELECT * FROM clips ORDER BY created_at DESC, id DESC")]


def delete_clip(con, clip):
    """Remove a prior index for one clip before that same video is re-analyzed."""
    frame_ids = [r[0] for r in con.execute("SELECT id FROM frames WHERE clip=?", (clip,))]
    if frame_ids:
        placeholders = ",".join("?" for _ in frame_ids)
        args = tuple(frame_ids)
        con.execute(f"DELETE FROM alerts WHERE frame_id IN ({placeholders})", args)
        con.execute(f"DELETE FROM detections WHERE frame_id IN ({placeholders})", args)
        con.execute(f"DELETE FROM frames_fts WHERE frame_id IN ({placeholders})", args)
        con.execute("DELETE FROM frames WHERE clip=?", (clip,))
    con.execute("DELETE FROM clips WHERE clip=?", (clip,))


def clear_all(con):
    con.executescript(
        "DELETE FROM alerts; DELETE FROM detections; DELETE FROM frames_fts; "
        "DELETE FROM frames; DELETE FROM clips;"
    )
    con.commit()
