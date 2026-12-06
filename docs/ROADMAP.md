# Blur Studio — Roadmap (Post-V1)

> Created using Google Gemini. Internal version until verified by a human.

Features intentionally excluded from Blur Studio V1 to keep the initial release focused, deterministic, and easy to verify:

## Planned for Future Releases
1. **Blur Profiles & Styles**: Configurable presets (strength, block count, solid black/pixel-only/strong Gaussian) per project or class.
2. **Manual Region Editing**: Draw, resize, move, or delete blur boxes directly in the review modal to cover missed details or remove false positives.
3. **Mask & Metadata Export**: Optional export of binary/alpha blur masks and structured JSON detection reports alongside blurred JPEGs.
4. **Water & Surface Reflections**: Dedicated heuristics or specialized detection pass for inverted/distorted reflections in water and mirrors.
5. **Review Queue & Sign-Off Workflow**: Per-photo "Approved / Flagged" status tracking, reviewer initials, and batch export gating until all `Check` and `0 blurred` photos are reviewed.
6. **Audit Log**: Tamper-evident local log of processed files, chosen thresholds, and reviewer sign-offs for compliance tracking.
7. **Video & Object Tracking**: Frame-by-frame video anonymization with temporal box tracking across frames.
