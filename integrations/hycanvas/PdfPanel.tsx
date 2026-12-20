// AGPL-3.0-only. Explicit PDF import/export entry point for the real editor.
import { useRef, useState } from "react";
import { createNode, type Node, type AssetRef } from "@hc/schema";
import { useEditor } from "@/store/editor";
import { PanelShell } from "./EditorPanels";
import { ExportDialog } from "./ExportDialog";

type Span = { id: string; text: string; font: string; size: number; color: string; flags: number; x: number; y: number; w: number; h: number };
type PdfPage = { index: number; width: number; height: number; background: string; spans: Span[] };

function fill(hex: string) {
  const n = parseInt(hex.slice(1), 16);
  return { type: "solid" as const, color: { srgb: { r: ((n >> 16) & 255) / 255, g: ((n >> 8) & 255) / 255, b: (n & 255) / 255, a: 1 } } };
}

export function PdfPanel() {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [docId, setDocId] = useState("");
  const [exportOpen, setExportOpen] = useState(false);

  async function importPdf(file: File) {
    setBusy(true); setError(""); setMessage("Uploading PDF to Kaggle and extracting text/styles…");
    try {
      const body = new FormData(); body.append("file", file);
      const upload = await fetch("/api/document/upload", { method: "POST", body });
      const source = await upload.json();
      if (!upload.ok) throw new Error(source.detail || "PDF upload failed");
      const response = await fetch(`/api/document/${source.id}/canvas`);
      const document = await response.json();
      if (!response.ok) throw new Error(document.detail || "PDF conversion failed");
      const assets: AssetRef[] = [];
      const pages = (document.pages as PdfPage[]).map(page => {
        const assetId = `hf-${source.id}-backdrop-${page.index}`;
        assets.push({ id: assetId, kind: "image", url: page.background, mime: "image/png", checksum: "" });
        const background = createNode("image", {
          name: "PDF artwork (locked backdrop)", locked: true,
          source: { assetId, naturalWidth: page.width, naturalHeight: page.height }, fit: "stretch",
          transform: { x: 0, y: 0, scaleX: 1, scaleY: 1, rotation: 0 },
          size: { width: page.width, height: page.height },
        } as Partial<Node>);
        const nodes: Node[] = [background, ...page.spans.map(span => createNode("text", {
          name: span.text.slice(0, 40), id: span.id,
          transform: { x: span.x, y: span.y, scaleX: 1, scaleY: 1, rotation: 0 },
          size: { width: Math.max(8, span.w + 2), height: Math.max(span.h, span.size * 1.4) },
          box: { mode: "autoHeight", width: Math.max(8, span.w + 2), height: Math.max(span.h, span.size * 1.4), verticalAlign: "top", autoFit: { enabled: false, min: 8, max: 512 } },
          content: [{ runs: [{ text: span.text, style: { fontFamily: span.font.replace(/^[A-Z]{6}\+/, ""), fontStyle: (span.flags & 16) ? ((span.flags & 2) ? "Bold Italic" : "Bold") : ((span.flags & 2) ? "Italic" : "Regular"), fontSize: span.size, fill: fill(span.color) } }], style: { align: "left", direction: "auto" } }],
        } as Partial<Node>))];
        return { width: page.width, height: page.height, nodes };
      });
      useEditor.getState().importPdfPages(pages, assets);
      setDocId(source.id);
      setMessage(`Imported ${pages.length} page(s) as editable text and locked artwork backdrops. ${document.note}`);
    } catch (e) { setError(e instanceof Error ? e.message : "Could not import PDF"); }
    finally { setBusy(false); }
  }

  return <PanelShell title="PDF documents">
    <div className="space-y-4 p-4 text-sm">
      <p>Upload a PDF into the design canvas. Select any imported text element, then open Humanizer to make selective edits.</p>
      <input ref={input} type="file" accept="application/pdf,.pdf" className="sr-only" aria-label="Choose a PDF" onChange={e => { const file = e.target.files?.[0]; e.target.value = ""; if (file) void importPdf(file); }} />
      <button type="button" disabled={busy} className="w-full rounded bg-neutral-900 p-3 text-white disabled:opacity-50" onClick={() => input.current?.click()}>{busy ? "Importing PDF…" : "Upload PDF"}</button>
      <p className="text-xs">PDF page artwork becomes a raster backdrop; text remains editable. Fonts can substitute if unavailable. Scanned pages remain images (no OCR). Up to 64 MB per file.</p>
      <button type="button" className="w-full rounded border p-3" onClick={() => setExportOpen(true)}>Download design as PDF</button>
      <p className="text-xs">In the export dialog choose PDF and the imported pages. Review the result before sharing.</p>
      {docId && <a className="block underline" href={`/api/document/${docId}/original.pdf`} download>Download untouched original PDF</a>}
      {message && <p role="status">{message}</p>}
      {error && <p role="alert">{error}</p>}
      <a className="block underline" href="/writing/#/models">Models &amp; GPUs</a>
    </div>
    <ExportDialog open={exportOpen} onClose={() => setExportOpen(false)} />
  </PanelShell>;
}
