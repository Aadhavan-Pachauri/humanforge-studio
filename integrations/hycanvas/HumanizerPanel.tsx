// AGPL-3.0-only. HyCanvas integration; distributed with source.
// Adapted against HyCanvas commit 1d253dc6f6e6e8baff49d5dbff44f11058e4e50d.
import { useState } from "react";
import { locate } from "@hc/editor";
import { useEditor } from "@/store/editor";
import { PanelShell } from "./EditorPanels";

type TextContent = { runs: { text: string }[] }[];

export function HumanizerPanel() {
  const selection = useEditor((s) => s.selection);
  useEditor((s) => s.rev);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [proposal, setProposal] = useState<{ id: string; before: string; after: string; snapshot: string } | null>(null);
  const id = selection.length === 1 ? selection[0] : null;
  const node = id ? locate(useEditor.getState().doc, id)?.node : null;
  const paragraphs = node?.type === "text" ? (node as unknown as { content: TextContent }).content : null;
  const text = paragraphs?.map((p) => p.runs.map((r) => r.text).join("")).join("\n") ?? "";
  const supported = !!node && !node.locked && !!paragraphs?.length && paragraphs.every((p) => p.runs.length === 1);

  async function rewrite() {
    if (!id || !supported || !text.trim()) return;
    const snapshot = JSON.stringify(paragraphs);
    setError(""); setProposal(null); setBusy(true);
    try {
      const response = await fetch("/api/humanize", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, save: false }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail?.message || result.detail || "Humanizer unavailable");
      if (typeof result.output !== "string") throw new Error("The model returned no text.");
      setProposal({ id, before: text, after: result.output, snapshot });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Humanizer unavailable");
    } finally { setBusy(false); }
  }

  function apply() {
    if (!proposal) return;
    const current = locate(useEditor.getState().doc, proposal.id)?.node;
    if (!current || current.type !== "text" || current.locked || selection.length !== 1 || selection[0] !== proposal.id ||
        JSON.stringify((current as unknown as { content: TextContent }).content) !== proposal.snapshot) {
      setError("The selection changed while the rewrite was prepared. Run it again.");
      setProposal(null);
      return;
    }
    useEditor.getState().setText(proposal.id, proposal.after);
    setProposal(null);
  }

  return <PanelShell title="Humanizer">
    <div className="space-y-3 p-4 text-sm">
      <p>Select one text element to prepare a rewrite. Review it before applying.</p>
      {!id && <p>Select one text element on the canvas.</p>}
      {id && !supported && <p>This selection is locked, not text, or has mixed inline styles. It is left unchanged.</p>}
      {supported && <>
        <label className="block font-medium" htmlFor="hf-before">Selected text</label>
        <textarea id="hf-before" className="w-full rounded border p-2" value={text} readOnly rows={5} />
        <button type="button" className="w-full rounded bg-neutral-900 p-2 text-white disabled:opacity-50" disabled={busy || !text.trim()} onClick={rewrite}>{busy ? "Preparing…" : "Prepare rewrite"}</button>
      </>}
      {error && <p role="alert">{error}</p>}
      {proposal && <>
        <label className="block font-medium" htmlFor="hf-after">Proposed text</label>
        <textarea id="hf-after" className="w-full rounded border p-2" value={proposal.after} readOnly rows={6} />
        <p>Applying uses the editor's undo history. Review the result and layout afterward.</p>
        <button type="button" className="w-full rounded border p-2" onClick={apply}>Apply to selected text</button>
      </>}
    </div>
  </PanelShell>;
}
