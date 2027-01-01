"""Local integration settings for third-party embeddable widgets.

Only embeddable content from the vendor's own HTTPS origin is stored, and the
app simply renders it inside an iframe for manual use. Nothing here automates
the widget, reads its contents or bypasses its access rules.
"""

from __future__ import annotations

import json
import re
import threading
from urllib.parse import urlparse

from app.config import settings

_LOCK = threading.RLock()
CLEVER_HOSTS = ("cleverhumanizer.ai", "www.cleverhumanizer.ai")


def _path():
    return settings.data_dir / "integrations.json"


def _read() -> dict:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write(data: dict) -> None:
    settings.ensure_dirs()
    path = _path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def extract_clever_embed_url(raw: str) -> str:
    """Accept a Clever iframe snippet or https URL on cleverhumanizer.ai."""
    text = str(raw or "").strip()
    if text.startswith("<"):
        match = re.search(r"<iframe[^>]+src=[\"']([^\"']+)[\"']", text, re.I)
        if not match:
            raise ValueError(
                "Could not find an iframe src in that snippet. In your Clever widget settings choose the "
                "'iframe' embed code (the script version is not accepted for safety) and paste it, or paste its https URL."
            )
        candidate = match.group(1)
    else:
        candidate = text
    candidate = candidate.replace("&amp;", "&").strip()
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    allowed = host in CLEVER_HOSTS or host.endswith(".cleverhumanizer.ai")
    if parsed.scheme != "https" or not allowed:
        raise ValueError("Only https widget URLs on cleverhumanizer.ai are allowed.")
    return candidate


def get_clever() -> dict:
    with _LOCK:
        url = str(_read().get("clever_embed_url", "") or "")
    return {
        "configured": bool(url),
        "embed_url": url,
        "allowed_hosts": list(CLEVER_HOSTS),
        "provider": "Clever AI Humanizer (cleverhumanizer.ai)",
        "api_status": "Public API is waitlist-only (POST /v1/detect and /v1/humanize are listed as coming soon).",
    }


def set_clever(raw: str) -> dict:
    """Save or clear the Clever embed URL. Empty string removes it."""
    if str(raw or "").strip():
        url = extract_clever_embed_url(raw)
    else:
        url = ""
    with _LOCK:
        data = _read()
        data["clever_embed_url"] = url
        _write(data)
    return get_clever()
