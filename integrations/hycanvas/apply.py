"""Versioned, repeatable HyCanvas integration upgrades; preserve user edits."""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

PIN = "1d253dc6f6e6e8baff49d5dbff44f11058e4e50d"
HERE = pathlib.Path(__file__).parent
OLD_PANEL_HASH = "c048a0dde0f527043fa92989fc06765c331393297311ed76efb09fcf5069e3e0"
RAIL = "frontend/src/components/editor/ToolRail.tsx"
STORE = "frontend/src/store/editor.ts"
PANEL_DIR = "frontend/src/components/editor/"
OLD_REPLACEMENTS = [
    ('import { BrandPanel } from "./BrandPanel";', 'import { BrandPanel } from "./BrandPanel";\nimport { HumanizerPanel } from "./HumanizerPanel";'),
    ('type Tool = "templates"', 'type Tool = "humanizer" | "templates"'),
    ('  { id: "ai", icon: Sparkles, label: "AI" },', '  { id: "ai", icon: Sparkles, label: "AI" },\n  { id: "humanizer", icon: Type, label: "Humanizer" },'),
    ('      case "text": return <TextPanel />;', '      case "text": return <TextPanel />;\n      case "humanizer": return <HumanizerPanel />;'),
]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replace_exact(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise SystemExit("Pinned source structure changed; refusing a partial patch.")
    return source.replace(old, new, 1)


def apply(root: pathlib.Path) -> str:
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise SystemExit(f"Unsupported revision {revision}; expected {PIN}")
    def original(path: str) -> str:
        return subprocess.check_output(["git", "-C", str(root), "show", f"HEAD:{path}"], text=True)
    base_rail = original(RAIL)
    legacy_rail = base_rail
    for old, new in OLD_REPLACEMENTS:
        legacy_rail = replace_exact(legacy_rail, old, new)
    rail = replace_exact(legacy_rail, 'type Tool = "humanizer"', 'type Tool = "pdf" | "humanizer"')
    rail = replace_exact(rail, 'import { HumanizerPanel } from "./HumanizerPanel";', 'import { HumanizerPanel } from "./HumanizerPanel";\nimport { PdfPanel } from "./PdfPanel";')
    rail = replace_exact(rail, '  { id: "humanizer", icon: Type, label: "Humanizer" },', '  { id: "humanizer", icon: Type, label: "Humanizer" },\n  { id: "pdf", icon: Upload, label: "PDF" },')
    rail = replace_exact(rail, '      case "humanizer": return <HumanizerPanel />;', '      case "humanizer": return <HumanizerPanel />;\n      case "pdf": return <PdfPanel />;')
    store = original(STORE)
    store = replace_exact(store, 'importPdfPages(pages: { width: number; height: number; nodes: Node[] }[]): void;', 'importPdfPages(pages: { width: number; height: number; nodes: Node[] }[], assets?: AssetRef[]): void;')
    store = replace_exact(store, 'importPdfPages: (imported) => {', 'importPdfPages: (imported, assets = []) => {')
    # Scope changes to this one operation, not similarly shaped undo operations.
    start, end = store.index('    importPdfPages:'), store.index('    applyTemplateFile:')
    block = store[start:end]
    block = replace_exact(block, '      const doc = get().doc;', '      const doc = get().doc;\n      ensureDocArrays(doc);\n      const refs = assets.filter(a => !doc.assets.some(x => x.id === a.id));')
    block = replace_exact(block, '() => { doc.pages.push(', '() => { doc.assets.push(...refs); doc.pages.push(')
    block = replace_exact(block, '() => { doc.pages.splice(at, made.length);', '() => { doc.pages.splice(at, made.length); for (const ref of refs) { const index = doc.assets.findIndex(a => a.id === ref.id); if (index >= 0) doc.assets.splice(index, 1); }')
    block = block.replace('      );\n    },', '      );\n      if (typeof window !== "undefined") for (const ref of refs) imageAssets.register(ref.id, ref.url);\n    },')
    store = store[:start] + block + store[end:]
    outputs = {RAIL: rail.encode(), STORE: store.encode(),
               PANEL_DIR + "HumanizerPanel.tsx": (HERE / "HumanizerPanel.tsx").read_bytes(),
               PANEL_DIR + "PdfPanel.tsx": (HERE / "PdfPanel.tsx").read_bytes()}
    manifest_path = root / ".humanforge-integration.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    # Validate every destination before writing ANY file. Known v1 generated
    # files can be upgraded; unrelated local changes are never discarded.
    for path, output in outputs.items():
        destination = root / path
        if not destination.exists():
            continue
        current = destination.read_bytes()
        accepted = {digest(output), previous.get(path)}
        if path in {RAIL, STORE}:
            accepted.add(digest(original(path).encode()))
        if path == RAIL:
            accepted.add(digest(legacy_rail.encode()))
        if path.endswith("HumanizerPanel.tsx"):
            accepted.add(OLD_PANEL_HASH)
        if digest(current) not in accepted:
            raise SystemExit(f"{path} has edits outside this integration; no files were changed.")
    for path, output in outputs.items():
        (root / path).write_bytes(output)
    manifest_path.write_text(json.dumps({path: digest(output) for path, output in outputs.items()}, indent=2))
    stamp = digest(b"".join(outputs.values()))
    (root / ".humanforge-integration-version").write_text(stamp)
    return stamp


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python apply.py /path/to/HyCanvas")
    print("HyCanvas PDF + Humanizer integration:", apply(pathlib.Path(sys.argv[1]).resolve()))
