# Verification record

Verified on 12 December 2026 in the local Windows workspace.

- `python -m backend.train`: completed; 23 classification configurations, 10 regression configurations, 5 clustering methods. Real supplied dataset; no synthetic metric placeholders.
- `python -m pytest -q`: **8 passed**. Covers grouped split disjointness and saved manifest, validation-based champion selection, inference/history, thresholds/margins, invalid input rejection, development-only setting search, exports/frontend routes, concept-space monotonicity and deterministic Q-learning.
- `npm run check`: passed JavaScript module syntax validation.
- FastAPI server: startup successful on localhost port 8000.
- Browser: visually inspected overview; ran a recorded trial through all models; inspected classification comparison; switched to regression; switched clustering to DBSCAN; opened data, feature, learning, syllabus and history sections without rendered error banners.

The API tests use an isolated temporary SQLite database. One browser demonstration prediction remains in the local demo history. A dependency deprecation warning from Starlette's httpx test client remains; it did not fail the tests. Docker, physical apparatus, hardware inference and public hosting were not tested.
