"""PDF document studio: text-box extraction, formatting vault, rebuild.

Workflow (the Canva-style loop you asked for):

1. Upload a PDF -> every text box is extracted with its formatting signature
   (font, size, color, bold/italic, position).
2. Formatting signatures are grouped and "set aside" — lock a style group and
   its boxes are never rewritten.
3. Humanize rewrites each unlocked text box independently.
4. Export rebuilds a PDF placing each rewritten box back at its original
   position with its original formatting.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path

from app.config import settings
from app.schemas import HumanizeOptions

_LOCK = threading.Lock()


def _docs_dir() -> Path:
    d = settings.data_dir / "documents"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _doc_path(doc_id: str) -> Path:
    safe = "".join(c for c in doc_id if c.isalnum() or c in "-_")
    return _docs_dir() / f"{safe}.json"


def _original_pdf_path(doc_id: str) -> Path:
    safe = "".join(c for c in doc_id if c.isalnum() or c in "-_")
    return _docs_dir() / f"{safe}.original.pdf"


def save_document(doc: dict) -> None:
    with _LOCK:
        _doc_path(doc["id"]).write_text(json.dumps(doc, indent=1), encoding="utf-8")


def load_document(doc_id: str) -> dict | None:
    path = _doc_path(doc_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_documents() -> list[dict]:
    out = []
    for path in sorted(_docs_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        boxes = sum(len(p.get("boxes", [])) for p in doc.get("pages", []))
        out.append(
            {
                "id": doc["id"],
                "title": doc.get("title", "Untitled"),
                "source_filename": doc.get("source_filename", ""),
                "created_at": doc.get("created_at", ""),
                "pages": len(doc.get("pages", [])),
                "boxes": boxes,
                "styles": len(doc.get("styles", [])),
            }
        )
    return out


def _style_key(font: str, size: float, color: str, bold: bool, italic: bool) -> str:
    return f"{font}|{round(size, 1)}|{color}|{'b' if bold else ''}{'i' if italic else ''}"


def _color_hex(value: int) -> str:
    return f"#{value & 0xFFFFFF:06x}"


def _hex_to_rgb(value: str) -> tuple[float, float, float]:
    raw = (value or "#000000").lstrip("#")
    try:
        return tuple(int(raw[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]
    except (ValueError, IndexError):
        return (0.0, 0.0, 0.0)


def extract_pdf(data: bytes, filename: str) -> dict:
    import fitz  # PyMuPDF — in core requirements

    doc = fitz.open(stream=data, filetype="pdf")
    doc_id = "doc_" + uuid.uuid4().hex[:10]
    pages: list[dict] = []
    style_counts: dict[str, int] = {}
    for pno, page in enumerate(doc):
        boxes: list[dict] = []
        payload = page.get_text("dict")
        for block in payload.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans).strip()
                if not text:
                    continue
                dom = max(spans, key=lambda s: len(s["text"]))
                font = str(dom.get("font", "Unknown"))
                size = float(dom.get("size", 12))
                color = _color_hex(int(dom.get("color", 0)))
                bold = "bold" in font.lower()
                italic = "italic" in font.lower() or "oblique" in font.lower()
                x0, y0, x1, y1 = line["bbox"]
                key = _style_key(font, size, color, bold, italic)
                style_counts[key] = style_counts.get(key, 0) + 1
                boxes.append(
                    {
                        "id": f"b{pno}_{len(boxes)}",
                        "page": pno,
                        "text": text,
                        "original_text": text,
                        "original_style_key": key,
                        "span_count": len(spans),
                        "runs": [{"text": span["text"], "bbox": list(span["bbox"]),
                                  "font": span.get("font", "Helvetica"), "size": span.get("size", 12),
                                  "color": _color_hex(int(span.get("color", 0))), "flags": span.get("flags", 0)} for span in spans],
                        "direction": list(line.get("dir", (1, 0))),
                        "origin": list(dom.get("origin", (x0, y1))),
                        "x": round(float(x0), 2),
                        "y": round(float(y0), 2),
                        "w": round(float(x1 - x0), 2),
                        "h": round(float(y1 - y0), 2),
                        "font": font,
                        "size": round(size, 1),
                        "color": color,
                        "bold": bold,
                        "italic": italic,
                        "style_key": key,
                        "humanized": False,
                    }
                )
        pages.append(
            {
                "index": pno,
                "width": round(float(page.rect.width), 2),
                "height": round(float(page.rect.height), 2),
                "boxes": boxes,
            }
        )
    styles = [
        {"key": key, "label": _style_label(key), "count": count, "locked": False}
        for key, count in sorted(style_counts.items(), key=lambda kv: -kv[1])
    ]
    result = {
        "id": doc_id,
        "title": filename.rsplit(".", 1)[0] if "." in filename else filename,
        "source_filename": filename,
        "has_original_pdf": True,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pages": pages,
        "styles": styles,
    }
    _original_pdf_path(doc_id).write_bytes(data)
    doc.close()
    save_document(result)
    return result


def canvas_document(doc: dict) -> dict:
    """Editable spans plus a text-free raster backdrop, with original PDF retained."""
    if not doc.get("has_original_pdf"):
        raise ValueError("Re-upload the PDF to import it into the design canvas.")
    pages = []
    for page in doc["pages"]:
        spans = []
        for box in page["boxes"]:
            if box.get("direction") != [1.0, 0.0]:
                continue  # rotated text stays in the background, not erased
            for i, run in enumerate(box.get("runs", [])):
                x0, y0, x1, y1 = run["bbox"]
                spans.append({**run, "id": f"hf-{doc['id']}-{box['id']}-{i}",
                              "x": x0, "y": y0, "w": x1-x0, "h": y1-y0})
        pages.append({"index": page["index"], "width": page["width"], "height": page["height"], "spans": spans,
                      "background": f"/api/document/{doc['id']}/pages/{page['index']}/background.png"})
    return {"id": doc["id"], "title": doc["title"], "pages": pages,
            "note": "Page artwork is rasterised; horizontal text is editable. Rotated text remains in the backdrop. The original PDF remains available separately."}


def page_background(doc: dict, page_index: int) -> Path:
    """Remove editable text only in a COPY; keep original images and drawings."""
    import fitz

    if page_index < 0 or page_index >= len(doc["pages"]):
        raise ValueError("PDF page not found.")
    original = _original_pdf_path(doc["id"])
    if not original.exists():
        raise ValueError("Original PDF is missing; re-upload the PDF.")
    output = _docs_dir() / f"{doc['id']}.page-{page_index}.background.png"
    if output.exists():
        return output
    with fitz.open(str(original)) as pdf:
        page = pdf[page_index]
        for box in doc["pages"][page_index]["boxes"]:
            if box.get("direction") == [1.0, 0.0]:
                page.add_redact_annot(fitz.Rect(box["x"], box["y"], box["x"]+box["w"], box["y"]+box["h"]), fill=False, cross_out=False)
        page.apply_redactions(images=0, graphics=0, text=0)
        scale = min(1.5, 4000 / max(page.rect.width, page.rect.height))
        page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).save(str(output))
    return output


def _style_label(key: str) -> str:
    parts = key.split("|")
    if len(parts) < 4:
        return key
    font, size, color, flags = parts[:4]
    style = "".join(c.upper() for c in flags) or "Regular"
    return f"{font} {size}pt {color} {style}"


def extract_text_document(text: str, filename: str) -> dict:
    doc_id = "doc_" + uuid.uuid4().hex[:10]
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()] or [text]
    boxes = []
    y = 56.0
    for i, para in enumerate(paragraphs):
        est_lines = max(1, -(-len(para) // 72))
        box_h = float(est_lines * 17 + 14)
        boxes.append(
            {
                "id": f"b0_{i}",
                "page": 0,
                "text": para,
                "x": 56.0,
                "y": round(y, 2),
                "w": 483.0,
                "h": round(box_h, 2),
                "font": "Helvetica",
                "size": 12.0,
                "color": "#111111",
                "bold": False,
                "italic": False,
                "style_key": _style_key("Helvetica", 12.0, "#111111", False, False),
                "humanized": False,
            }
        )
        y += box_h + 18.0
    result = {
        "id": doc_id,
        "title": filename.rsplit(".", 1)[0] if "." in filename else filename,
        "source_filename": filename,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pages": [{"index": 0, "width": 595.0, "height": 842.0, "boxes": boxes}],
        "styles": [{"key": boxes[0]["style_key"], "label": _style_label(boxes[0]["style_key"]), "count": len(boxes), "locked": False}],
    }
    save_document(result)
    return result


def find_box(doc: dict, box_id: str) -> dict | None:
    for page in doc.get("pages", []):
        for box in page.get("boxes", []):
            if box["id"] == box_id:
                return box
    return None


def locked_style_keys(doc: dict) -> set[str]:
    return {s["key"] for s in doc.get("styles", []) if s.get("locked")}


def humanize_document(doc: dict, humanizer, options: HumanizeOptions, box_ids: list[str] | None = None, progress=None) -> dict:
    locked = locked_style_keys(doc)
    wanted = set(box_ids) if box_ids else None
    done = 0
    total = sum(len(page.get("boxes", [])) for page in doc.get("pages", []))
    for page in doc.get("pages", []):
        for box in page.get("boxes", []):
            if box.get("style_key") in locked:
                continue
            if wanted is not None and box["id"] not in wanted:
                continue
            text = box.get("text", "").strip()
            if len(text) < 3:
                continue
            rewritten = humanizer.humanize(text, options, round_index=1)
            if rewritten and rewritten.strip():
                box["text"] = rewritten.strip()
                box["humanized"] = True
                done += 1
                if progress:
                    progress(done, total)
    doc["last_humanized_boxes"] = done
    save_document(doc)
    return doc


def add_box(doc: dict, payload: dict) -> dict:
    page_idx = int(payload.get("page", 0))
    if not doc.get("pages"):
        doc["pages"] = [{"index": 0, "width": 595.0, "height": 842.0, "boxes": []}]
    while page_idx >= len(doc["pages"]):
        doc["pages"].append({"index": len(doc["pages"]), "width": 595.0, "height": 842.0, "boxes": []})
    page = doc["pages"][page_idx]
    font = str(payload.get("font", "Helvetica"))
    size = float(payload.get("size", 16))
    color = str(payload.get("color", "#111111"))
    bold = bool(payload.get("bold", False))
    italic = bool(payload.get("italic", False))
    key = _style_key(font, size, color, bold, italic)
    box = {
        "id": f"b{page_idx}_{uuid.uuid4().hex[:6]}",
        "page": page_idx,
        "text": str(payload.get("text", "New text")),
        "x": float(payload.get("x", 56)),
        "y": float(payload.get("y", 56 + len(page["boxes"]) * 40)),
        "w": float(payload.get("w", 320)),
        "h": float(payload.get("h", 48)),
        "font": font,
        "size": round(size, 1),
        "color": color,
        "bold": bold,
        "italic": italic,
        "style_key": key,
        "humanized": False,
    }
    page["boxes"].append(box)
    styles = {s["key"]: s for s in doc.get("styles", [])}
    if key in styles:
        styles[key]["count"] += 1
    else:
        styles[key] = {"key": key, "label": _style_label(key), "count": 1, "locked": False}
    doc["styles"] = list(styles.values())
    save_document(doc)
    return doc


def _font_name(box: dict) -> str:
    font = (box.get("font") or "").lower()
    bold, italic = bool(box.get("bold")), bool(box.get("italic"))
    if any(k in font for k in ("times", "serif", "roman", "georgia", "garamond")):
        return "tibi" if bold and italic else "tibo" if bold else "tiit" if italic else "tiro"
    return "hebi" if bold and italic else "hebo" if bold else "heit" if italic else "helv"


def export_pdf(doc: dict) -> Path:
    import fitz

    path = _docs_dir() / f"{doc['id']}-export.pdf"
    original = _original_pdf_path(doc["id"])
    if doc.get("has_original_pdf"):
        if not original.exists():
            raise ValueError("The original PDF is missing. Re-upload it before exporting.")
        edits = [box for page in doc["pages"] for box in page["boxes"]
                 if box.get("text") != box.get("original_text") or box.get("style_key") != box.get("original_style_key")]
        if not edits:
            path.write_bytes(original.read_bytes())
            return path
        out_doc = fitz.open(str(original))
        try:
            # Refuse edits we cannot faithfully place instead of dropping content.
            for box in edits:
                text = box.get("text", "")
                if box.get("span_count") != 1 or box.get("direction") != [1.0, 0.0]:
                    raise ValueError("A changed text box has mixed formatting or rotated text. Export is paused to avoid damaging the original PDF.")
                if box.get("style_key") != box.get("original_style_key"):
                    raise ValueError("PDF formatting edits are not yet supported safely. Revert the style change before export.")
                if any(ord(char) > 255 for char in text) or "\n" in text:
                    raise ValueError("A changed text box needs a non-Latin font or multiple lines. Export is paused to avoid losing text.")
                font = str(box.get("font", "")).lower()
                if not any(name in font for name in ("helvetica", "times", "courier")):
                    raise ValueError(f"The font {box.get('font')} cannot yet be restored reliably. Export is paused.")
                width = fitz.get_text_length(text, fontname=_font_name(box), fontsize=float(box["size"]))
                if width > float(box["w"]) + 2:
                    raise ValueError("A rewrite does not fit its original text box. Shorten it before exporting.")
                rect = fitz.Rect(box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"])
                for other in doc["pages"][box["page"]]["boxes"]:
                    if other["id"] != box["id"]:
                        other_rect = fitz.Rect(other["x"], other["y"], other["x"] + other["w"], other["y"] + other["h"])
                        if rect.intersects(other_rect):
                            raise ValueError("A changed text box overlaps another box. Export is paused to protect surrounding text.")
            for box in edits:
                page = out_doc[box["page"]]
                rect = fitz.Rect(box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"])
                page.add_redact_annot(rect, fill=False, cross_out=False)
            for page in out_doc:
                page.apply_redactions(images=0, graphics=0, text=0)
            for box in edits:
                out_doc[box["page"]].insert_text(
                    tuple(box["origin"]), box.get("text", ""), fontname=_font_name(box),
                    fontsize=float(box["size"]), color=_hex_to_rgb(str(box["color"])),
                )
            out_doc.save(str(path))
        finally:
            out_doc.close()
        return path
    if str(doc.get("source_filename", "")).lower().endswith(".pdf"):
        raise ValueError("This document predates original-PDF preservation. Re-upload it before exporting.")
    out_doc = fitz.open()
    for page in doc.get("pages", []):
        pdf_page = out_doc.new_page(width=float(page.get("width", 595)), height=float(page.get("height", 842)))
        for box in page.get("boxes", []):
            rect = fitz.Rect(box["x"], box["y"], box["x"] + max(24, box["w"]), box["y"] + max(14, box["h"]))
            size = float(box.get("size", 12))
            color = _hex_to_rgb(str(box.get("color", "#000000")))
            text = box.get("text", "")
            remaining = pdf_page.insert_textbox(rect, text, fontname=_font_name(box), fontsize=size, color=color)
            if remaining < 0:
                # Textbox too tight for the extracted rect: fall back to point
                # insertion with manual wrapping so nothing is ever dropped.
                import textwrap

                per_line = max(12, int(max(24, box["w"]) / (size * 0.52)))
                cursor_y = box["y"] + size
                for line in textwrap.wrap(text, width=per_line) or [text]:
                    pdf_page.insert_text(
                        (box["x"], cursor_y), line, fontname=_font_name(box), fontsize=size, color=color
                    )
                    cursor_y += size * 1.25
    out_doc.save(str(path))
    out_doc.close()
    return path


def export_text(doc: dict) -> Path:
    lines: list[str] = []
    for page in doc.get("pages", []):
        lines.append(f"--- Page {page.get('index', 0) + 1} ---")
        for box in sorted(page.get("boxes", []), key=lambda b: (b.get("y", 0), b.get("x", 0))):
            lines.append(box.get("text", ""))
            lines.append("")
    path = _docs_dir() / f"{doc['id']}-export.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
