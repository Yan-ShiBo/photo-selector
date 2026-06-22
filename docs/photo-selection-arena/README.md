# Photo Selection Arena Notes

This folder documents the June 2026 fix for the arena selection workflow:

- `issue.md`: user-visible failures, root causes, and final resolution.
- `architecture.md`: backend/frontend flow for grouped photo selection and two-image AI compare.
- `interaction-design.md`: arena controls, keyboard behavior, and click semantics.
- `verification.md`: commands and runtime checks used to verify the fix.

The important product rule is simple: clicking a photo zooms; choosing a winner uses the left/right buttons or keyboard arrows. The AI compare button returns a visible difference summary and a selection recommendation without leaking `<think>` output.
