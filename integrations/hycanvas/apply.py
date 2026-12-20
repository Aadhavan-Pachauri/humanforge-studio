"""Install the Humanizer rail on the explicitly pinned HyCanvas checkout.

This changes only the checkout passed by the operator and refuses an unknown
revision or an already-modified ToolRail instead of overwriting changes.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

PIN = "1d253dc6f6e6e8baff49d5dbff44f11058e4e50d"


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python apply.py /path/to/HyCanvas", file=sys.stderr)
        return 2
    root = pathlib.Path(sys.argv[1]).resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise SystemExit(f"Unsupported HyCanvas revision {revision}; expected {PIN}")
    rail = root / "frontend/src/components/editor/ToolRail.tsx"
    panel = rail.with_name("HumanizerPanel.tsx")
    if panel.exists():
        raise SystemExit("HumanizerPanel.tsx already exists; not overwriting it")
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--", str(rail)], text=True).strip():
        raise SystemExit("ToolRail.tsx has local changes; not overwriting them")
    source = rail.read_text(encoding="utf-8")
    replacements = [
        ('import { BrandPanel } from "./BrandPanel";', 'import { BrandPanel } from "./BrandPanel";\nimport { HumanizerPanel } from "./HumanizerPanel";'),
        ('type Tool = "templates"', 'type Tool = "humanizer" | "templates"'),
        ('  { id: "ai", icon: Sparkles, label: "AI" },', '  { id: "ai", icon: Sparkles, label: "AI" },\n  { id: "humanizer", icon: Type, label: "Humanizer" },'),
        ('      case "text": return <TextPanel />;', '      case "text": return <TextPanel />;\n      case "humanizer": return <HumanizerPanel />;'),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise SystemExit("Unexpected ToolRail.tsx structure; no files changed")
        source = source.replace(old, new, 1)
    shutil.copyfile(pathlib.Path(__file__).with_name("HumanizerPanel.tsx"), panel)
    rail.write_text(source, encoding="utf-8")
    print("Installed Humanizer panel. Rebuild HyCanvas and retain this AGPL source.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
