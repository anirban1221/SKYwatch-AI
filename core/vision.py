"""Turns video or text into the common frame format:
{"frame_index": int, "offset_s": float, "description": str,
 "motion_score": float, "jpeg_bytes": bytes | None,
 "detections": [{"entity", "type", "colour", "label", "activity"}]}

`parse_text` handles simulated text frames (no API).
`analyse_video` uses Gemini when configured, or falls back to offline OpenCV analysis.
"""
import json
import os
import re

from .gemini import client_with_retries, has_gemini, is_quota_error, model_chain
from . import groq_client

COLOURS = ("white", "black", "blue", "red", "silver", "grey", "green", "yellow")
VEHICLES = ("truck", "car", "van", "bus", "bike", "motorcycle", "pickup")
PEOPLE = ("person", "man", "woman", "people", "intruder")
ACTIVITIES = ("loitering", "fighting", "stealing", "climbing", "breaking",
              "parking", "walking", "running", "standing")


def parse_text(offset_s, text):
    words = re.findall(r"[a-z]+", text.lower())
    colour = next((w for w in words if w in COLOURS), "")
    activity = next((w for w in words if w in ACTIVITIES), "present")
    detections = []
    # Preserve specific model phrases like "Ford F150" when present in text
    model_match = re.search(r"\b(ford\s+f[- ]?150)\b", text, re.IGNORECASE)
    for type_, vocab in (("vehicle", VEHICLES), ("person", PEOPLE)):
        name = " ".join(w for w in words if w in vocab)
        if name or (type_ == "vehicle" and model_match):
            c = colour if type_ == "vehicle" else ""
            if type_ == "vehicle" and model_match:
                base_name = model_match.group(1)
            else:
                base_name = name
            label = f"{c} {base_name}".strip()
            detections.append({
                "entity": label.lower(),
                "type": type_,
                "colour": c,
                "label": label,
                "activity": activity,
            })
    return {
        "offset_s": offset_s,
        "description": text,
        "motion_score": 1.0,
        "jpeg_bytes": None,
        "detections": detections,
    }


PROMPT = """You are analysing frames from a security drone at: {location}.
Each image is preceded by its original video frame index and time offset in seconds.
Report only what is clearly visible. Do not guess identities or intentions.
Give each distinct person or vehicle a stable entity id and reuse it across frames.
Known entities from earlier clips (reuse the id only if clearly the same): {known}
Return JSON: a list with one item per supplied frame. Copy frame_index and offset_s exactly:
{{"frame_index": integer, "offset_s": number, "description": string, "detections": [
  {{"entity": string, "type": "person"|"vehicle"|"other", "colour": string,
    "label": string, "activity": string}}]}}"""


def extract_frames_with_stats(path, every_s=2, max_s=0, motion_thresh=0.012):
    """Extract sampled frames with motion-change deduplication.
    Returns (kept_list, stats) where kept_list items are (frame_index, offset_s, jpeg_bytes, motion_score).
    """
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration_s = frame_count / fps if frame_count > 0 else 0.0
    if max_s is None or max_s <= 0:
        max_s = duration_s
    step = max(1, round(fps * every_s))
    kept = []
    stats = {
        "frames_total": 0,
        "frames_kept": 0,
        "frames_skipped": 0,
        "duration_s": round(duration_s, 1),
    }
    prev_gray = None
    i = 0

    while i / fps < max_s:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            stats["frames_total"] += 1
            h, w = frame.shape[:2]
            scale = min(1.0, 960 / max(h, w))
            resized = cv2.resize(frame, (int(w * scale), int(h * scale)))
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            if prev_gray is None:
                motion_score = 1.0
            else:
                diff = cv2.absdiff(prev_gray, gray)
                motion_score = float(diff.mean() / 255.0)

            if prev_gray is None or motion_score >= motion_thresh:
                ok_jpg, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok_jpg:
                    kept.append((i, round(i / fps, 1), buf.tobytes(), round(motion_score, 4)))
                    prev_gray = gray
                    stats["frames_kept"] += 1
            else:
                stats["frames_skipped"] += 1
        i += 1

    cap.release()
    return kept, stats


def extract_frames(path, every_s=2, max_s=30):
    """Backward-compatible generator yielding (source_frame_index, offset_s, jpeg_bytes)."""
    kept, _ = extract_frames_with_stats(path, every_s=every_s, max_s=max_s, motion_thresh=0.0)
    for frame_index, offset_s, jpeg_bytes, _ in kept:
        yield frame_index, offset_s, jpeg_bytes


def _estimate_colour(bgr_crop):
    import cv2

    if bgr_crop.size == 0:
        return ""
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv.mean(axis=(0, 1))
    if v < 55:
        return "black"
    if s < 40 and v > 175:
        return "white"
    if s < 40:
        return "grey"
    if h < 12 or h > 165:
        return "red"
    if 12 <= h < 35:
        return "yellow"
    if 35 <= h < 85:
        return "green"
    if 85 <= h < 130:
        return "blue"
    return ""


def analyse_video_offline(path, location, every_s=2, max_s=30, motion_thresh=0.012):
    """Deterministic OpenCV fallback when no Gemini API key is configured."""
    import cv2
    import numpy as np

    kept, stats = extract_frames_with_stats(
        path, every_s=every_s, max_s=max_s, motion_thresh=motion_thresh
    )
    if not kept:
        raise ValueError("No frames could be read from this video.")

    hog_cls = getattr(cv2, "HOGDescriptor", None)
    hog = None
    if hog_cls is not None and hasattr(cv2, "HOGDescriptor_getDefaultPeopleDetector"):
        hog = hog_cls()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    frames = []
    prev_gray = None
    for frame_index, offset_s, jpeg_bytes, motion_score in kept:
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        detections = []
        if hog is not None:
            rects, _ = hog.detectMultiScale(img, winStride=(8, 8), padding=(8, 8), scale=1.05)
            for p_idx in range(min(3, len(rects))):
                detections.append({
                    "entity": f"person_{p_idx + 1}",
                    "type": "person",
                    "colour": "",
                    "label": "person",
                    "activity": "standing" if motion_score < 0.04 else "walking",
                })

        if prev_gray is not None and not detections:
            diff = cv2.absdiff(prev_gray, gray)
            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            big = [c for c in contours if cv2.contourArea(c) > 900]
            if big:
                c = max(big, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(c)
                area = cv2.contourArea(c)
                colour = _estimate_colour(img[y:y + h, x:x + w])
                if h > w * 1.3 and area < 5000:
                    type_, label = "person", "person"
                elif area >= 3000:
                    type_, label = "vehicle", f"{colour} vehicle".strip()
                else:
                    type_, label = "other", "moving object"
                detections.append({
                    "entity": f"{type_}_1",
                    "type": type_,
                    "colour": colour if type_ == "vehicle" else "",
                    "label": label,
                    "activity": "standing" if motion_score < 0.03 else "moving",
                })

        prev_gray = gray
        if detections:
            desc = f"Patrol frame at {location}: " + ", ".join(
                f"{d['label']} ({d['activity']})" for d in detections
            )
        else:
            desc = f"Patrol frame at {location}: clear scene (motion={motion_score:.3f})"

        frames.append({
            "frame_index": frame_index,
            "offset_s": offset_s,
            "description": desc,
            "motion_score": motion_score,
            "jpeg_bytes": jpeg_bytes,
            "detections": detections,
        })

    return frames, stats


GROQ_PROMPT = """You are analysing frames from a security drone at: {location}.
Each image is preceded by its original video frame index and time offset in seconds.
Report only what is clearly visible. Do not guess identities or intentions.
Give each distinct person or vehicle a stable entity id and reuse it across frames.
Known entities from earlier clips (reuse the id only if clearly the same): {known}
Return a JSON object with a "frames" list containing one item per supplied frame. Copy frame_index and offset_s exactly:
{{"frames": [{{"frame_index": integer, "offset_s": number, "description": string, "detections": [
  {{"entity": string, "type": "person"|"vehicle"|"other", "colour": string,
    "label": string, "activity": string}}]}}]}}"""


def _normalize_batch_items(result, batch_meta, known_entities):
    normalized, seen_offsets = [], set()
    for item in result:
        offset = round(float(item.get("offset_s", 0.0)), 1)
        nearest = min(batch_meta, key=lambda value: abs(value - offset))
        frame_index, jpeg_bytes, motion_score = batch_meta[nearest]
        dets = item.get("detections") or []
        item.update({
            "frame_index": frame_index,
            "offset_s": nearest,
            "jpeg_bytes": jpeg_bytes,
            "motion_score": motion_score,
            "detections": dets,
        })
        normalized.append(item)
        seen_offsets.add(nearest)
        known_entities.extend(dets)
    return normalized, seen_offsets


def _run_groq_batches(kept, location, known_entities, stats):
    """Analyze frames using Groq Vision (max 3 images per request)."""
    frames, errors, model_names = [], [], []
    for start in range(0, len(kept), 3):
        sub = kept[start:start + 3]
        prompt_text = GROQ_PROMPT.format(location=location, known=json.dumps(known_entities[-60:]))
        batch_meta = {off: (idx, img, mot) for idx, off, img, mot in sub}
        try:
            items, used_model = groq_client.analyse_batch(prompt_text, sub)
            model_names.append(used_model)
            normalized, seen_offsets = _normalize_batch_items(items, batch_meta, known_entities)
            frames.extend(normalized)
            for frame_index, offset_s, jpeg_bytes, motion_score in sub:
                if offset_s not in seen_offsets:
                    frames.append({
                        "frame_index": frame_index,
                        "offset_s": offset_s,
                        "description": f"Frame sampled at {offset_s:.1f}s; no VLM description was returned.",
                        "detections": [],
                        "jpeg_bytes": jpeg_bytes,
                        "motion_score": motion_score,
                    })
        except Exception as exc:
            errors.append(f"Groq frames {sub[0][0]}-{sub[-1][0]}: {exc}")
            return None, errors
    return (frames, model_names), errors


def _cap_vlm_frames(kept, max_vlm_frames=20):
    """Uniformly subsample extracted frames when a long clip exceeds max_vlm_frames."""
    if max_vlm_frames and len(kept) > max_vlm_frames:
        positions = [round(i * (len(kept) - 1) / (max_vlm_frames - 1)) for i in range(max_vlm_frames)]
        return [kept[pos] for pos in positions]
    return kept


def analyse_video(path, location, known=(), every_s=2, max_s=0, motion_thresh=0.0, use_gemini=True, max_vlm_frames=0):
    """Extract frames and analyse via Gemini -> Groq -> OpenCV fallback.
    Returns (frames, stats).
    """
    provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower()
    want_vlm = use_gemini and (has_gemini() or groq_client.has_groq())
    if not want_vlm:
        frames, stats = analyse_video_offline(
            path, location, every_s=every_s, max_s=max_s, motion_thresh=motion_thresh
        )
        stats["analysis_model"] = "offline-opencv"
        stats["analysis_models"] = ["offline-opencv"]
        return frames, stats

    kept, stats = extract_frames_with_stats(
        path, every_s=every_s, max_s=max_s, motion_thresh=motion_thresh
    )
    if not kept:
        raise ValueError("No frames could be read from this video.")

    kept = _cap_vlm_frames(kept, max_vlm_frames=max_vlm_frames)
    stats["frames_kept"] = len(kept)
    stats["frames_skipped"] = max(0, stats["frames_total"] - len(kept))

    known_entities = list(known)
    frames, errors, model_names = [], [], []
    gemini_active = (provider != "groq") and has_gemini()

    if gemini_active:
        client, types = client_with_retries(os.environ["GEMINI_API_KEY"])
        batch_size = 12
        for start in range(0, len(kept), batch_size):
            batch = kept[start:start + batch_size]
            parts = [PROMPT.format(location=location, known=json.dumps(known_entities[-80:]))]
            batch_meta = {}
            for frame_index, offset_s, jpeg_bytes, motion_score in batch:
                batch_meta[offset_s] = (frame_index, jpeg_bytes, motion_score)
                parts.append(f"frame_index={frame_index}, offset_s={offset_s}")
                parts.append(types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"))

            result, batch_errors, quota_hit = None, [], False
            for model_name in model_chain():
                try:
                    reply = client.models.generate_content(
                        model=model_name,
                        contents=parts,
                        config=types.GenerateContentConfig(response_mime_type="application/json"),
                    )
                    result = json.loads(reply.text)
                    model_names.append(model_name)
                    break
                except Exception as exc:
                    batch_errors.append(f"{model_name}: {exc}")
                    if is_quota_error(exc):
                        quota_hit = True

            if result is None:
                errors.append(f"Gemini frames {batch[0][0]}-{batch[-1][0]}: {'; '.join(batch_errors)}")
                # Fail over remaining batches to Groq immediately if Groq is configured
                if groq_client.has_groq():
                    remaining = kept[start:]
                    groq_res, groq_errs = _run_groq_batches(remaining, location, known_entities, stats)
                    errors.extend(groq_errs)
                    if groq_res is not None:
                        g_frames, g_models = groq_res
                        frames.extend(g_frames)
                        model_names.extend(g_models)
                        break
                if quota_hit:
                    break
                continue

            normalized, seen_offsets = _normalize_batch_items(result, batch_meta, known_entities)
            frames.extend(normalized)
            for frame_index, offset_s, jpeg_bytes, motion_score in batch:
                if offset_s not in seen_offsets:
                    frames.append({
                        "frame_index": frame_index,
                        "offset_s": offset_s,
                        "description": f"Frame sampled at {offset_s:.1f}s; no VLM description was returned.",
                        "detections": [],
                        "jpeg_bytes": jpeg_bytes,
                        "motion_score": motion_score,
                    })
    elif groq_client.has_groq():
        groq_res, groq_errs = _run_groq_batches(kept, location, known_entities, stats)
        errors.extend(groq_errs)
        if groq_res is not None:
            g_frames, g_models = groq_res
            frames.extend(g_frames)
            model_names.extend(g_models)

    # Final safety net: if VLM calls produced no analyzed frames, use OpenCV fallback
    if not frames:
        frames, stats = analyse_video_offline(
            path, location, every_s=every_s, max_s=max_s, motion_thresh=motion_thresh
        )
        model_names = ["offline-opencv"]
        if errors:
            stats["analysis_warning"] = "VLM quota/error triggered OpenCV fallback: " + "; ".join(errors)[-400:]
    elif errors:
        stats["analysis_warning"] = "; ".join(errors)[-500:]

    frames.sort(key=lambda item: item["offset_s"])
    stats["analysis_models"] = list(dict.fromkeys(model_names))
    if stats["analysis_models"]:
        stats["analysis_model"] = ", ".join(stats["analysis_models"])
    return frames, stats


def summarize_frames(frames, location, return_model=False):
    """Create a one-sentence scene summary via Gemini -> Groq -> deterministic fallback."""
    descriptions = [
        f.get("description", "") for f in frames
        if f.get("description") and "Gemini analysis was unavailable" not in f.get("description", "")
    ]
    if not descriptions:
        raise ValueError("No frame descriptions are available to summarize.")

    sampled = descriptions
    if len(sampled) > 40:
        positions = [round(i * (len(sampled) - 1) / 39) for i in range(40)]
        sampled = [sampled[index] for index in positions]

    provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower()
    if provider != "groq" and has_gemini():
        context = "\n".join(sampled)
        client, _ = client_with_retries(os.environ["GEMINI_API_KEY"])
        for model_name in model_chain():
            try:
                reply = client.models.generate_content(
                    model=model_name,
                    contents=(
                        "Write exactly one concise sentence summarizing only the visible events "
                        f"in these security-drone frame descriptions at {location}. "
                        f"Do not infer identities, intent, or events not stated.\n\n{context}"
                    ),
                )
                summary = (reply.text or "").strip().strip('"')
                if summary:
                    return (summary, model_name) if return_model else summary
            except Exception:
                pass

    if groq_client.has_groq():
        try:
            summary, model_name = groq_client.summarize(sampled, location)
            return (summary, f"groq/{model_name}") if return_model else summary
        except Exception:
            pass

    labels = []
    for f in frames:
        for d in f.get("detections", []):
            if d["label"] not in labels:
                labels.append(d["label"])
    if not labels:
        summary = f"Routine drone patrol at {location} captured {len(frames)} indexed frames with no notable detections."
    else:
        summary = f"Drone patrol at {location} observed {', '.join(labels[:4])} across {len(frames)} indexed frames."
    return (summary, "rule-summary") if return_model else summary
