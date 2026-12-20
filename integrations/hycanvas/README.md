# HyCanvas Humanizer integration

This directory contains an AGPL-3.0 integration for the real HyCanvas editor,
not a reimplementation of Canva. The Kaggle launcher applies it to the pinned
upstream checkout and builds the production binary.

## Behavior

- Adds a **Humanizer** tab to the editor's left tool rail.
- Accepts one unlocked text element with uniform inline styling.
- Calls the same-origin HumanForge `/api/humanize` endpoint.
- Shows the proposed rewrite before applying it.
- Refuses to apply if the selection or text changed during the request.
- Applies through HyCanvas's undoable `setText` operation.

The upstream editor supplies the rest of the design surface: templates,
shapes, presentations, video, whiteboards, collaboration, brand kits,
background removal and exports.

## Apply manually

```bash
python integrations/hycanvas/apply.py /path/to/HyCanvas
cd /path/to/HyCanvas
npm ci
npm run build:dist
```

The installer refuses unknown upstream revisions, existing panel files and
modified `ToolRail.tsx` files. The pinned revision is recorded in `apply.py`.

## License and source

HyCanvas is AGPL-3.0-only. This integration is distributed under the same
license. When hosting the modified application, keep the complete corresponding
source available, including the upstream checkout and these integration files.
Do not remove upstream copyright, license or trademark notices.
