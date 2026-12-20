"""Bounded background text requests, so long GPU work survives tunnel timeouts."""
from __future__ import annotations

import threading
import time
import uuid

_LOCK = threading.Lock()
_CAPACITY = threading.Semaphore(2)
_JOBS: dict[str, dict] = {}


def get(job_id: str) -> dict | None:
    with _LOCK:
        return dict(_JOBS[job_id]) if job_id in _JOBS else None


def start(operation) -> dict:
    with _LOCK:
        if sum(j['state'] in {'queued', 'running'} for j in _JOBS.values()) >= 10:
            raise ValueError('The GPU queue is full. Wait for a current job to finish.')
        for job_id in list(_JOBS):
            if len(_JOBS) < 30:
                break
            if _JOBS[job_id]['state'] in {'done', 'error'}:
                del _JOBS[job_id]
        job_id = 'textjob_' + uuid.uuid4().hex
        row = {'id': job_id, 'state': 'queued', 'created_at': time.time(), 'result': None, 'error': None}
        _JOBS[job_id] = row
    def run():
        with _CAPACITY:
            with _LOCK:
                row['state'] = 'running'
            try:
                result = operation()
                with _LOCK:
                    row.update(state='done', result=result)
            except Exception as exc:
                detail = getattr(exc, 'detail', None)
                if isinstance(detail, dict):
                    message = detail.get('message', str(detail)) + ' ' + detail.get('hint', '')
                else:
                    message = str(detail or exc) + ' ' + str(getattr(exc, 'hint', ''))
                with _LOCK:
                    row.update(state='error', error=message.strip())
    threading.Thread(target=run, daemon=True).start()
    return dict(row)
