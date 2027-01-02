"""HumanForge API server.

Serves the Kaggle/QuillBot-inspired studio UI, the adversarial humanizer, the
AI detector and the full local writing suite. Neural models are loaded lazily
by the engine registry; demo mode runs anywhere.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from app import __version__ as VERSION
from app.config import BASE_DIR, STATIC_DIR, settings
from app.core import (
    citations,
    document_jobs,
    history,
    integrations,
    pdf_studio,
    settings_store,
    web_similarity,
    writing_jobs,
)
from app.core.metrics import text_stats
from app.core.system import gpu_diagnostics, gpu_info, torch_available
from app.engines import registry, suite
from app.engines.base import ModelNotReady
from app.engines.gan import GanOrchestrator, detection_schema
from app.models import manager
from app.schemas import DetectRequest, GanRequest, HumanizeRequest
from app.schemas_suite import (
    CitationRequest,
    GrammarRequest,
    ParaphraseRequest,
    PlagiarismRequest,
    SettingsPatch,
    SummarizeRequest,
    TranslateRequest,
    WebSimilarityRequest,
    WriterRequest,
    WriterRewriteRequest,
)

app = FastAPI(title="HumanForge Studio", version=VERSION, docs_url="/api/docs", redoc_url=None)

# Optional cloud-box guard: when HUMANFORGE_CLOUD_TOKEN is set (e.g. by
# scripts/colab_setup.sh), every /api call must carry the matching
# X-HumanForge-Token header. /api/health stays open for quick liveness checks.
_CLOUD_TOKEN = os.environ.get("HUMANFORGE_CLOUD_TOKEN", "").strip()
_CLOUD_COOKIE = "hf_cloud_token"


@app.middleware("http")
async def cloud_token_guard(request: Request, call_next):
    if _CLOUD_TOKEN and request.url.path.startswith("/api/") and request.url.path != "/api/health":
        provided = request.headers.get("x-humanforge-token") or request.cookies.get(_CLOUD_COOKIE)
        if provided != _CLOUD_TOKEN:
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing X-HumanForge-Token header. Visit /unlock?token=... once in your browser to unlock this box."})
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".html", ".js", ".css")):
        # Never let browsers keep stale UI JS/CSS after an update (model lists live there).
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


@app.get("/unlock")
def unlock_cloud_box(token: str = ""):
    """One browser visit unlocks the UI on a token-protected cloud box."""
    if _CLOUD_TOKEN and token != _CLOUD_TOKEN:
        raise HTTPException(status_code=403, detail="Invalid unlock token.")
    response = RedirectResponse("/", status_code=302)
    response.set_cookie(_CLOUD_COOKIE, token or "open", max_age=7 * 24 * 3600, samesite="lax")
    return response


@app.exception_handler(ModelNotReady)
async def model_not_ready_handler(_request: Request, exc: ModelNotReady) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": {"message": str(exc), "hint": exc.hint}})

_ENGINES: dict = {}
_ENGINE_MODELS: dict[str, str] = {}
_ENGINES_LOCK = threading.Lock()
_SHARED_DETECTOR = None


def _seq2seq_available(key: str) -> bool:
    spec = manager.get_spec(key)
    return manager.downloaded_path(spec) is not None


_MODEL_TO_SEQ2SEQ = {
    "bart": "bart-humanizer",
    "t5": "t5-humanizer",
    "flan-t5-base": "flan-t5-base-humanizer",
    "flan-t5-base-ft": "flan-t5-base-ft-humanizer",
    "flan-t5-base-style": "flan-t5-base-style-humanizer",
    "flan-t5-base-focus": "flan-t5-base-focus-humanizer",
    "flan-t5-base-gan": "flan-t5-base-gan-humanizer",
    "flan-t5-base-remote": "flan-t5-base-remote-humanizer",
    "flan-t5-base-cc": "flan-t5-base-cc-humanizer",
    "textsight-t5-base": "t5-base-humanizer",
}
# Lightweight, Mac-friendly order for "auto" (each uses ~1 GB RAM). The
# change-conditioned SFT copy is preferred once trained; otherwise the custom
# SFT copy, then the base HF T5 checkpoints.
_AUTO_SEQ2SEQ_ORDER = (
    "flan-t5-base-style-humanizer",
    "flan-t5-base-cc-humanizer",
    "flan-t5-base-ft-humanizer",
    "flan-t5-base-humanizer",
    "t5-base-humanizer",
    "t5-humanizer",
)
_AUTO_MODEL_ORDER = (
    ("flan-t5-base-style", "flan-t5-base-style-humanizer"),
    ("flan-t5-base-cc", "flan-t5-base-cc-humanizer"),
    ("flan-t5-base-ft", "flan-t5-base-ft-humanizer"),
    ("flan-t5-base", "flan-t5-base-humanizer"),
    ("textsight-t5-base", "t5-base-humanizer"),
    ("t5", "t5-humanizer"),
)
_SEQ2SEQ_KEYS = (
    "flan-t5-base-style-humanizer",
    "stack2-humanizer",
    "flan-t5-base-focus-humanizer",
    "flan-t5-base-gan-humanizer",
    "flan-t5-base-remote-humanizer",
    "flan-t5-base-cc-humanizer",
    "flan-t5-base-ft-humanizer",
    "flan-t5-base-humanizer",
    "t5-base-humanizer",
    "t5-humanizer",
    "bart-humanizer",
)


def _shared_detector():
    """One detector instance shared by every request/model (saves ~120 MB+ per copy)."""
    global _SHARED_DETECTOR
    if _SHARED_DETECTOR is None:
        _SHARED_DETECTOR = registry.build_detector_engine()
    return _SHARED_DETECTOR


def _process_rss_mb() -> float | None:
    try:
        import os as _os
        import subprocess as _subprocess

        out = _subprocess.run(
            ["ps", "-o", "rss=", "-p", str(_os.getpid())],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        if out:
            return round(int(out) / 1024, 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        import resource
        import sys as _sys

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(value / (1024 * 1024) if _sys.platform == "darwin" else value / 1024, 1)
    except Exception:  # noqa: BLE001
        return None


def _free_runtime_memory() -> None:
    import gc
    import sys as _sys

    gc.collect()
    try:
        torch = _sys.modules.get("torch")
        if torch is not None and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def memory_status() -> dict:
    return {
        "process_rss_mb": _process_rss_mb(),
        "cached_engines": len(_ENGINES),
        "loaded_humanizer_models": sorted(set(_ENGINE_MODELS.values())),
        "note": "Only one humanizer model stays loaded at a time; the detector is shared.",
    }


def _resolve_auto_model(model: str, mode: str, external_url: str, seq_ready: dict,
                         twelve_ready: bool, open4b_ready: bool) -> str:
    """Resolve 'auto' to a concrete model so detect + humanize share one cached engine."""
    if model != "auto" or mode == "mock":
        return model
    if external_url:
        return "configured"
    if seq_ready.get("stack2-humanizer"):
        # Best local quality: Stack v2 (reversed-SFT copy + cadence + independent
        # ChatGPT-RoBERTa/local Critic + repetition/meaning guards).
        return "style-stack"
    for name, key in _AUTO_MODEL_ORDER:
        if seq_ready.get(key):
            return name
    if twelve_ready:
        return "12b"
    if open4b_ready:
        return "open4b"
    if seq_ready.get("bart-humanizer"):
        return "bart"
    return "auto"


def _get_engines(model: str = "auto") -> tuple[GanOrchestrator, object, object]:
    import os

    from app.engines.open4b import find_gguf

    with _ENGINES_LOCK:
        mode = registry.engine_mode()
        backend = str(settings_store.get_value("detection.backend", "classifier"))
        spec = manager.get_spec("humanizer")
        external_url = os.environ.get("HUMANFORGE_HUMANIZER_URL", "").strip()
        twelve_ready = mode != "mock" and manager.downloaded_path(spec) is not None
        open4b_ready = mode != "mock" and find_gguf() is not None
        rnn_ready = mode != "mock" and (
            BASE_DIR / "data/finetuned/rnn-humanizer-t5-base/rnn_refiner.pt"
        ).is_file()
        seq_ready = {
            seq_key: mode != "mock" and _seq2seq_available(seq_key) for seq_key in _SEQ2SEQ_KEYS
        }
        resolved = _resolve_auto_model(model, mode, external_url, seq_ready, twelve_ready, open4b_ready)
        key = (
            f"{mode}:{backend}:{resolved}:{int(twelve_ready)}:{int(open4b_ready)}:"
            f"{int(bool(external_url))}:{''.join('1' if seq_ready[k] else '0' for k in _SEQ2SEQ_KEYS)}:"
            f"{spec.repo}:{spec.spec.get('file')}"
        )
        if key not in _ENGINES:
            if resolved == "configured" and not external_url:
                raise ModelNotReady("No custom humanizer endpoint is configured.", "Set HUMANFORGE_HUMANIZER_URL in .env.")
            if resolved == "bonsai":
                raise ModelNotReady("Bonsai is a general writing model, not your specialised humanizer.", "Select the specialised checkpoint or configure your own endpoint.")
            if resolved == "open4b" and not open4b_ready:
                raise ModelNotReady(
                    "Open Humanizer 4B (Q4_K_M, 2.5 GB) is not downloaded.",
                    "Download gohumanize/gohumanize-open-humanizer gguf/gohumanize-open-humanizer-Q4_K_M.gguf into data/models, or set HUMANFORGE_OPEN4B_GGUF.",
                )
            if resolved == "stack" and mode != "mock" and not seq_ready["flan-t5-base-ft-humanizer"]:
                raise ModelNotReady(
                    "Humanizer Stack needs the custom SFT T5-base copy first.",
                    "Train it with scripts/build_humanizer_sft_dataset.py and scripts/finetune_flan_t5_base_humanizer.py.",
                )
            if resolved == "style-stack" and mode != "mock" and not seq_ready["stack2-humanizer"]:
                raise ModelNotReady(
                    "Humanizer Stack v2 needs its reversed-SFT copy (stack2-humanizer) first.",
                    "Train/restore data/finetuned/stack2-humanizer-t5-base (scripts/build_reversed_rewrite_sft.py + scripts/finetune_flan_t5_base_humanizer.py).",
                )
            if resolved == "rnn" and mode != "mock" and not rnn_ready:
                raise ModelNotReady(
                    "The RNN Refiner humanizer is not trained yet.",
                    "Run scripts/train_rnn_refiner.py (saves to data/finetuned/rnn-humanizer-t5-base).",
                )
            detector = _shared_detector()
            if resolved == "stack":
                if mode == "mock":
                    humanizer = registry.build_engines()[0]
                else:
                    from app.engines.humanizer_stack import HumanizerStack

                    humanizer = HumanizerStack()
            elif resolved == "style-stack":
                if mode == "mock":
                    humanizer = registry.build_engines()[0]
                else:
                    from app.engines.humanizer_stack import HumanizerStack

                    humanizer = HumanizerStack("stack2-humanizer")
            elif resolved == "rnn":
                if mode == "mock":
                    humanizer = registry.build_engines()[0]
                else:
                    from app.engines.rnn_humanizer import RNNHumanizer

                    humanizer = RNNHumanizer()
            elif resolved in _MODEL_TO_SEQ2SEQ:
                from app.engines.seq2seq_humanizer import Seq2SeqHumanizer

                humanizer = Seq2SeqHumanizer(_MODEL_TO_SEQ2SEQ[resolved])
            elif resolved == "open4b":
                from app.engines.open4b import get_open4b_engine

                humanizer = get_open4b_engine()
            elif resolved == "12b":
                from app.engines.selective import SelectiveHumanizer

                humanizer = SelectiveHumanizer()
            elif resolved == "configured" or resolved == "auto":
                humanizer = registry.build_engines()[0]
            else:
                raise ModelNotReady(
                    f"Unknown humanizer model: {resolved}",
                    "Choose auto, flan-t5-base-style, style-stack, flan-t5-base-focus, flan-t5-base-gan, flan-t5-base-remote, flan-t5-base-cc, flan-t5-base-ft, stack, rnn, flan-t5-base, textsight-t5-base, t5, bart, open4b, 12b or configured.",
                )
            # RAM: evict every previously loaded humanizer so only one stays in memory.
            removed_models = set()
            for old_key in list(_ENGINES):
                if old_key == key:
                    continue
                removed_models.add(_ENGINE_MODELS.get(old_key, ""))
                _ENGINES.pop(old_key, None)
                _ENGINE_MODELS.pop(old_key, None)
            if "open4b" in removed_models and resolved != "open4b":
                try:
                    from app.engines.open4b import stop_open4b_server

                    stop_open4b_server()
                except Exception:  # noqa: BLE001
                    pass
            if removed_models:
                _free_runtime_memory()
            _ENGINES[key] = (GanOrchestrator(humanizer, detector), humanizer, detector)
            _ENGINE_MODELS[key] = resolved
        return _ENGINES[key]


def _humanize_options(req: HumanizeRequest | GanRequest):
    return req.options


def _maybe_save(kind: str, source: str, output: str, meta: dict, enabled: bool = True) -> None:
    if not enabled or not bool(settings_store.get_value("interface.autosave_history", True)):
        return
    try:
        history.add_run(kind, source, output, meta)
    except Exception:
        pass


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, ModelNotReady):
        return HTTPException(status_code=503, detail={"message": str(exc), "hint": exc.hint})
    return HTTPException(status_code=500, detail=str(exc))


@app.on_event("startup")
def _startup() -> None:
    settings.ensure_dirs()
    history.init_db()


@app.on_event("shutdown")
def _shutdown() -> None:
    from app.models.runtime import pool

    pool.shutdown()
    try:
        from app.engines.open4b import stop_open4b_server

        stop_open4b_server()
    except Exception:  # noqa: BLE001
        pass


@app.get("/api/health")
def health() -> dict:
    readiness = registry.model_readiness()
    return {
        "ok": True,
        "version": VERSION,
        "engine_mode": readiness["mode"],
        "readiness": readiness,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


@app.get("/api/system")
def system() -> dict:
    gpus = gpu_info()
    readiness = registry.model_readiness()
    from app.engines.neural_common import memory_plan

    return {
        "version": VERSION,
        "engine_mode": readiness["mode"],
        "readiness": readiness,
        "torch_available": torch_available(),
        "cuda_available": bool(gpus),
        "gpu_count": len(gpus),
        "gpus": gpus,
        "gpu_diagnostics": gpu_diagnostics(),
        "settings_file": str(settings.settings_file),
        "allow_download": bool(settings_store.get_value("models.allow_download", False) or settings.allow_download),
        "gpu_mode": str(settings_store.get_value("models.gpu_mode", "dedicated")),
        "memory_plan": memory_plan(),
        "memory": memory_status(),
    }


@app.get("/api/modes")
def modes() -> dict:
    return {"modes": suite.MODES}


@app.get("/api/examples")
def examples() -> dict:
    return {
        "documents": [
            {
                "id": "ai-explainer",
                "title": "How AI summarisation works",
                "kind": "essay",
                "text": "Artificial intelligence systems can process large volumes of information at remarkable speed. They identify patterns, summarise key points, and generate responses that often appear coherent. However, speed alone does not guarantee understanding. A robust system must preserve meaning, respect context, and avoid inventing details that were never present in the source material. In conclusion, the future of summarisation depends on combining efficiency with accuracy.",
            },
            {
                "id": "research-note",
                "title": "Research note on remote work",
                "kind": "report",
                "text": "Remote work has fundamentally transformed modern organisations. Furthermore, digital collaboration tools have enabled distributed teams to coordinate seamlessly across geographic boundaries. It is important to note that productivity outcomes vary significantly. Moreover, employee wellbeing depends on trust, autonomy, and clear communication. Ultimately, long-term success requires thoughtful policies rather than permanent surveillance.",
            },
            {
                "id": "human-story",
                "title": "A human opening",
                "kind": "story",
                "text": "The train was already moving when Mara reached the platform. She laughed, out of breath, because of course it was. Her coffee sloshed onto a perfectly good notebook, which was annoying and somehow exactly right for Tuesday.",
            },
        ]
    }


# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------


@app.get("/api/settings")
def get_settings() -> dict:
    return settings_store.schema_payload()


@app.put("/api/settings")
def put_settings(payload: SettingsPatch) -> dict:
    try:
        values = settings_store.update_values(payload.values)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"values": values}


@app.post("/api/settings/reset")
def reset_settings(payload: dict | None = None) -> dict:
    keys = (payload or {}).get("keys")
    return {"values": settings_store.reset_values(keys)}


# ----------------------------------------------------------------------
# Third-party embeddable widget settings
# ----------------------------------------------------------------------


@app.get("/api/integrations/clever")
def get_clever_widget() -> dict:
    return integrations.get_clever()


@app.put("/api/integrations/clever")
def put_clever_widget(payload: dict) -> dict:
    try:
        return integrations.set_clever(str((payload or {}).get("url", "")))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------


@app.get("/api/models")
def list_models() -> dict:
    from app.models.runtime import pool, server_binary
    rows = manager.model_status()
    for row in rows:
        row["runtime"] = pool.status(row["key"])
    return {
        "models": rows,
        "cuda_backend_built": server_binary().is_file(),
        "gpu_diagnostics": gpu_diagnostics(),
        "readiness": registry.model_readiness(),
        "allow_download": bool(settings_store.get_value("models.allow_download", False) or settings.allow_download),
        "cache_dir": str(manager.hf_cache_dir()),
        "gpus": gpu_info(),
    }


@app.put("/api/models/{key}/configuration")
def configure_checkpoint(key: str, payload: dict) -> dict:
    from app.models.runtime import pool
    try:
        # Validate before unloading the current model.
        result = manager.configure_model(key, payload)
        pool.unload(key)
        return result
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/models/{key}/load")
def load_checkpoint(key: str) -> dict:
    from app.models.runtime import pool
    try:
        return pool.load(key)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/models/{key}/unload")
def unload_checkpoint(key: str) -> dict:
    from app.models.runtime import pool
    try:
        return pool.unload(key)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/models/download")
def download_models(payload: dict) -> dict:
    keys = payload.get("keys") or ["humanizer", "detector"]
    if not isinstance(keys, list):
        raise HTTPException(status_code=422, detail="keys must be a list")
    # Runtime toggle comes from settings or environment. run.sh --download-models
    # sets the env flag before launch; users can also enable it in Settings.
    if not (settings.allow_download or bool(settings_store.get_value("models.allow_download", False))):
        raise HTTPException(
            status_code=403,
            detail="Downloads are disabled. Enable 'Allow in-app downloads' in Settings or restart with ./run.sh --download-models.",
        )
    try:
        job = manager.download_jobs.start([str(k) for k in keys])
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return job


@app.get("/api/models/jobs")
def list_jobs() -> dict:
    return {"jobs": manager.download_jobs.list()}


@app.get("/api/models/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = manager.download_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


# ----------------------------------------------------------------------
# Detection / humanization / GAN
# ----------------------------------------------------------------------


@app.post("/api/detect")
def detect(req: DetectRequest) -> dict:
    try:
        # Detection only needs the shared detector; never loads/evicts a humanizer.
        detector = _shared_detector()
        result = detector.detect(req.text, req.sensitivity)
        out = detection_schema(result).model_dump()
        out["stats"] = {**out.get("stats", {}), **text_stats(req.text)}
        _maybe_save("detect", req.text, req.text, {"overall": out["overall"], "verdict": out["verdict"]})
        return out
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc) from exc


@app.post("/api/humanize")
def humanize(req: HumanizeRequest) -> dict:
    import difflib
    started = time.perf_counter()
    try:
        _gan, humanizer, _d = _get_engines(req.model)
        raw_output = humanizer.humanize(req.text, req.options)

        # Post-processing pipeline: grammar repair + entity guard + structural check
        from app.core.postprocess import postprocess
        output, warnings = postprocess(
            req.text, raw_output,
            preserve_entities=req.options.preserve_entities,
            keep_structure=req.options.keep_structure,
        )
        warnings = list(getattr(humanizer, "last_warnings", []) or []) + warnings

        changed = 1 - difflib.SequenceMatcher(None, req.text.split(), output.split(), autojunk=False).ratio()
        selection = getattr(humanizer, "last_selection", None) or {}
        note = "Humanizer output for review. Post-processed for grammar and entity preservation."
        before_score = selection.get("detector_before")
        after_score = selection.get("detector_after")
        if before_score is not None and after_score is not None:
            method_note = selection.get("method_note") or (
                "The engine generated several drafts and kept the one with the lowest local score."
            )
            note = (
                f"Local detector (sensitivity 0.50): {before_score:.0%} → {after_score:.0%} AI. "
                f"{method_note} This is not a guarantee about external detectors — "
                "check the result in the Detector tab and review facts."
            )
        result = {"input": req.text, "output": output, "engine": getattr(humanizer, "used_engine", humanizer.name),
                  "changed_fraction": round(changed, 4), "elapsed_ms": int((time.perf_counter()-started)*1000),
                  "before": None, "after": None,
                  "detector_before": before_score, "detector_after": after_score,
                  "note": note,
                  "raw_output": raw_output if raw_output != output else None}
        result["warnings"] = warnings
        _maybe_save("humanize", req.text, output, {"engine": result["engine"]}, req.save)
        return result
    except Exception as exc:
        raise _error(exc) from exc


@app.post("/api/gan")
def run_gan(req: GanRequest) -> dict:
    try:
        gan, _h, _d = _get_engines(req.model)
        result = gan.run(req)
        _maybe_save("gan", req.text, result.output, {"before": result.before.overall, "after": result.after.overall, "meaning": result.meaning.score, "rounds": result.accepted_rounds}, req.save)
        return result.model_dump()
    except Exception as exc:
        raise _error(exc) from exc


def _stream_events(producer) -> StreamingResponse:
    q: queue.Queue = queue.Queue()

    def progress(event: dict) -> None:
        q.put(event)

    def worker() -> None:
        try:
            producer(progress)
        except Exception as exc:  # noqa: BLE001
            q.put({"type": "error", "message": str(exc), "hint": getattr(exc, "hint", "")})
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def gen():
        while True:
            event = q.get()
            if event is None:
                break
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/gan/stream")
def run_gan_stream(req: GanRequest) -> StreamingResponse:
    gan, _h, _d = _get_engines(req.model)
    def producer(progress):
        result = gan.run(req, progress=progress)
        _maybe_save("gan", req.text, result.output, {"before": result.before.overall, "after": result.after.overall, "meaning": result.meaning.score, "rounds": result.accepted_rounds}, req.save)
    return _stream_events(producer)


@app.post("/api/paraphrase/stream")
def paraphrase_stream(req: ParaphraseRequest) -> StreamingResponse:
    def producer(progress):
        progress({"type": "phase", "phase": "paraphrasing", "message": f"Applying {suite.MODES[req.mode]['label']} mode"})
        result = registry.paraphrase_smart(req.text, req.mode, req.strength, req.seed, req.custom_instruction)
        if req.save:
            _maybe_save("paraphrase", req.text, result["output"], {"mode": req.mode})
        progress({"type": "done", "result": result})
    return _stream_events(producer)


# ----------------------------------------------------------------------
# QuillBot-class suite
# ----------------------------------------------------------------------


@app.post("/api/plagiarism/web")
def web_plagiarism(req: WebSimilarityRequest) -> dict:
    """Search scholarly records only after the user consents to sending excerpts."""
    return web_similarity.search_openalex(req.text)


@app.post("/api/paraphrase")
def paraphrase(req: ParaphraseRequest) -> dict:
    if req.mode == "custom" and not req.custom_instruction.strip():
        raise HTTPException(status_code=422, detail="Describe the custom writing style first.")
    result = registry.paraphrase_smart(req.text, req.mode, req.strength, req.seed, req.custom_instruction)
    _maybe_save("paraphrase", req.text, result["output"], {"mode": req.mode}, req.save)
    return result


@app.post("/api/writing-jobs")
def submit_writing_job(payload: dict) -> dict:
    from pydantic import ValidationError
    try:
        kind = payload.get('kind')
        if kind == 'humanize':
            req = HumanizeRequest(**payload.get('request', {}))
            return writing_jobs.start(lambda: humanize(req))
        if kind == 'paraphrase':
            para = ParaphraseRequest(**payload.get('request', {}))
            return writing_jobs.start(lambda: paraphrase(para))
        raise ValueError('Choose humanize or paraphrase.')
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get('/api/writing-jobs/{job_id}')
def get_writing_job(job_id: str) -> dict:
    row = writing_jobs.get(job_id)
    if not row:
        raise HTTPException(status_code=404, detail='Job expired or the writing server restarted.')
    return row


@app.post("/api/grammar")
def grammar(req: GrammarRequest) -> dict:
    result = registry.grammar_smart(req.text)
    _maybe_save("grammar", req.text, result["corrected"], {"score": result["score"], "issues": len(result["issues"])}, req.save)
    return result


@app.post("/api/summarize")
def summarize(req: SummarizeRequest) -> dict:
    result = registry.summarize_smart(req.text, req.level)
    _maybe_save("summarize", req.text, result["summary"], {"level": req.level}, req.save)
    return result


@app.post("/api/writer")
def writer(req: WriterRequest) -> dict:
    result = registry.writer_smart(req.topic, req.tone, req.length, req.seed)
    _maybe_save("writer", req.topic, result["text"], {"tone": req.tone, "length": req.length}, req.save)
    return result


@app.post("/api/writer/rewrite")
def writer_rewrite(req: WriterRewriteRequest) -> dict:
    from app.engines.suite_neural import NeuralWriter

    if registry._neural_ready("writer"):
        try:
            output = registry._neural("writer", NeuralWriter).rewrite(req.text, tone=req.tone)
            engine = "Bonsai 8B writer"
        except Exception as exc:
            if registry.engine_mode() == "real":
                raise ModelNotReady(f"Writer model failed: {exc}", "Check the writer model server.") from exc
            output = registry.paraphrase_smart(req.text, "fluency", 65)["output"]
            engine = "local-fallback"
    else:
        output = registry.paraphrase_smart(req.text, "fluency", 65)["output"]
        engine = "local-fluency"
    _maybe_save("writer-rewrite", req.text, output, {"tone": req.tone}, req.save)
    return {"output": output, "engine": engine}


@app.get("/api/citation/lookup")
def citation_lookup(doi: str) -> dict:
    try:
        return citations.lookup_doi(doi)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/citation")
def citation(req: CitationRequest) -> dict:
    data = req.model_dump()
    result = suite.format_citation(data)
    _maybe_save("citation", str(data.get("title") or "Citation"), result["citation"], {"style": result["style"]}, req.save)
    return result


@app.post("/api/plagiarism")
def plagiarism(req: PlagiarismRequest) -> dict:
    sources = [s.model_dump() for s in req.sources]
    corpus: list[dict] = []
    if req.include_history:
        try:
            for run in history.export_runs()[:100]:
                if run.get("input_text") and run["input_text"] != req.text:
                    corpus.append({"title": f"History #{run['id']}", "text": run["input_text"]})
        except Exception:
            corpus = []
    result = suite.plagiarism_check(req.text, sources, corpus)
    _maybe_save("plagiarism", req.text, req.text, {"overall": result["overall"], "sources": len(result["sources"])}, req.save)
    return result


@app.post("/api/translate")
def translate(req: TranslateRequest) -> dict:
    result = registry.translate_smart(req.text, req.source, req.target)
    _maybe_save("translate", req.text, result["translation"], {"source": req.source, "target": req.target}, req.save)
    return result


# ----------------------------------------------------------------------
# Document Studio (PDF text boxes + formatting vault)
# ----------------------------------------------------------------------


@app.post("/api/document/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:  # noqa: B008
    data = await file.read(64 * 1024 * 1024 + 1)
    if len(data) > 64 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF upload limit is 64 MB per file.")
    name = file.filename or "document.pdf"
    try:
        if name.lower().endswith(".pdf") or data[:5] == b"%PDF-":
            doc = pdf_studio.extract_pdf(data, name)
        elif name.lower().endswith((".txt", ".md")):
            doc = pdf_studio.extract_text_document(data.decode("utf-8", "replace"), name)
        else:
            raise HTTPException(status_code=422, detail="Only PDF, TXT and Markdown documents are supported.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not read document: {exc}") from exc
    return doc


@app.get("/api/documents")
def list_documents() -> dict:
    return {"documents": pdf_studio.list_documents()}


@app.get("/api/document/{doc_id}")
def get_document(doc_id: str) -> dict:
    doc = pdf_studio.load_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@app.get("/api/document/{doc_id}/canvas")
def get_canvas_document(doc_id: str) -> dict:
    doc = get_document(doc_id)
    try:
        return pdf_studio.canvas_document(doc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/document/{doc_id}/pages/{page_index}/background.png")
def get_page_background(doc_id: str, page_index: int):
    doc = get_document(doc_id)
    try:
        return FileResponse(pdf_studio.page_background(doc, page_index), media_type="image/png")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/document/{doc_id}/original.pdf")
def original_document(doc_id: str):
    doc = get_document(doc_id)
    path = pdf_studio._original_pdf_path(doc_id)  # noqa: SLF001
    if not path.exists():
        raise HTTPException(status_code=404, detail="Original PDF not found.")
    return FileResponse(path, media_type="application/pdf", filename=doc["source_filename"])


@app.post("/api/document/{doc_id}/humanize")
def humanize_document(doc_id: str, payload: dict) -> dict:
    doc = pdf_studio.load_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    _gan, humanizer, _det = _get_engines(str(payload.get("model", "auto")))
    from app.schemas import HumanizeOptions

    options = HumanizeOptions(**payload.get("options", {})) if payload.get("options") else HumanizeOptions()
    box_ids = payload.get("box_ids") or None
    updated = pdf_studio.humanize_document(doc, humanizer, options, box_ids)
    _maybe_save("document", updated.get("title", "Document"), updated.get("title", ""), {"boxes": updated.get("last_humanized_boxes", 0)}, False)
    return updated


@app.post("/api/document/{doc_id}/humanize-jobs")
def start_document_job(doc_id: str, req: dict) -> dict:
    from app.schemas import HumanizeOptions
    _gan, humanizer, _detector = _get_engines(str(req.get("model", "auto")))
    try:
        return document_jobs.start(doc_id, humanizer, HumanizeOptions(**req.get("options", {})))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/document-jobs/{job_id}")
def get_document_job(job_id: str) -> dict:
    row = document_jobs.status(job_id)
    if not row:
        raise HTTPException(status_code=404, detail="Job not found. Jobs are in-memory and do not survive a server restart.")
    return row


@app.post("/api/document/{doc_id}/boxes")
def add_document_box(doc_id: str, payload: dict) -> dict:
    doc = pdf_studio.load_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return pdf_studio.add_box(doc, payload)


@app.patch("/api/document/{doc_id}/boxes/{box_id}")
def patch_document_box(doc_id: str, box_id: str, payload: dict) -> dict:
    doc = pdf_studio.load_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    box = pdf_studio.find_box(doc, box_id)
    if not box:
        raise HTTPException(status_code=404, detail="Text box not found")
    for field in ("text", "x", "y", "w", "h", "font", "size", "color", "bold", "italic"):
        if field in payload:
            box[field] = payload[field]
    box["style_key"] = pdf_studio._style_key(str(box.get("font", "")), float(box.get("size", 12)), str(box.get("color", "#000000")), bool(box.get("bold")), bool(box.get("italic")))  # noqa: SLF001
    pdf_studio.save_document(doc)
    return doc


@app.post("/api/document/{doc_id}/styles/lock")
def lock_document_style(doc_id: str, payload: dict) -> dict:
    doc = pdf_studio.load_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    key = str(payload.get("key", ""))
    locked = bool(payload.get("locked", True))
    for style in doc.get("styles", []):
        if style["key"] == key:
            style["locked"] = locked
    pdf_studio.save_document(doc)
    return doc


@app.post("/api/document/{doc_id}/export")
def export_document(doc_id: str, payload: dict):
    doc = pdf_studio.load_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    fmt = str(payload.get("format", "pdf")).lower()
    if fmt == "txt":
        path = pdf_studio.export_text(doc)
        return FileResponse(path, media_type="text/plain", filename=f"{doc.get('title', 'document')}.txt")
    try:
        path = pdf_studio.export_pdf(doc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return FileResponse(path, media_type="application/pdf", filename=f"{doc.get('title', 'document')}.pdf")


@app.post("/api/document/background-remove")
async def remove_background(file: UploadFile = File(...)) -> Response:  # noqa: B008
    data = await file.read()
    try:
        from rembg import remove  # optional dependency (requirements-models)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Background removal needs the optional rembg runtime. Install it with: pip install rembg (see requirements-models.txt).",
        ) from exc
    out = remove(data)
    return Response(content=out, media_type="image/png")


# ----------------------------------------------------------------------
# History
# ----------------------------------------------------------------------


@app.get("/api/history")
def list_history(limit: int = 30, offset: int = 0, kind: str | None = None, q: str | None = None) -> dict:
    return {"items": history.list_runs(limit=limit, offset=offset, kind=kind, q=q), "counts": history.counts_by_kind()}


@app.get("/api/history/export")
def export_history() -> dict:
    return {"items": history.export_runs()}


@app.get("/api/history/{run_id}")
def get_history(run_id: int) -> dict:
    item = history.get_run(run_id)
    if not item:
        raise HTTPException(status_code=404, detail="Run not found")
    return item


@app.delete("/api/history/{run_id}")
def delete_history(run_id: int) -> dict:
    if not history.delete_run(run_id):
        raise HTTPException(status_code=404, detail="Run not found")
    return {"ok": True}


@app.delete("/api/history")
def clear_history() -> dict:
    return {"deleted": history.clear_runs()}


# ----------------------------------------------------------------------
# Static SPA
# ----------------------------------------------------------------------

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def root() -> FileResponse:
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return JSONResponse({"service": "HumanForge", "version": VERSION})


@app.get("/{full_path:path}")
def spa_fallback(full_path: str, request: Request):
    if full_path.startswith("api/") or full_path.startswith("static/"):
        raise HTTPException(status_code=404, detail="Not found")
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    raise HTTPException(status_code=404, detail="Not found")
