"""Whole-PDF jobs return immediately, avoiding tunnel request timeouts."""
from __future__ import annotations

import threading
import time
import uuid

from app.core import pdf_studio

_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}


def status(job_id: str) -> dict | None:
    with _LOCK:
        return dict(_JOBS[job_id]) if job_id in _JOBS else None


def start(doc_id: str, humanizer, options) -> dict:
    document = pdf_studio.load_document(doc_id)
    if not document:
        raise ValueError("Document not found.")
    with _LOCK:
        if any(j["document"] == doc_id and j["state"] in {"queued", "running"} for j in _JOBS.values()):
            raise ValueError("This document already has an active humanizing job.")
        job_id = "pdfjob_" + uuid.uuid4().hex[:12]
        row = {"id": job_id, "document": doc_id, "state": "queued", "completed_boxes": 0,
               "total_boxes": sum(len(p["boxes"]) for p in document["pages"]), "error": None, "created_at": time.time()}
        _JOBS[job_id] = row
    def run():
        try:
            with _LOCK:
                row["state"] = "running"
            def progress(done, total):
                with _LOCK:
                    row.update(completed_boxes=done, total_boxes=total)
            result = pdf_studio.humanize_document(document, humanizer, options, progress=progress)
            with _LOCK:
                row.update(state="done", completed_boxes=result["last_humanized_boxes"])
        except Exception as exc:
            with _LOCK:
                row.update(state="error", error=str(exc))
    threading.Thread(target=run, daemon=True).start()
    return dict(row)
