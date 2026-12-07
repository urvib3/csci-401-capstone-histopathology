# D7 documentation website

The public documentation hub is served at `https://urvib3.github.io/csci-401-capstone-histopathology/site/` and is linked from the existing `/deliverable7/` results page. That results URL remains valid; its scientific content and figures are preserved.

## Content and provenance

- Canonical guide sources/exports: `Project_Docs_D7/PanNuke/`, `BCSS/` and `Architecture/`.
- Architecture/runbook originated in Abhishek's branch commit `55a4dff`. The integration includes the source history and documentation corrections described in `Project_Docs_D7/Architecture/HANDOFF.md`.
- `scripts/build_d7_handoff_site.py` copies public HTML/PDF/figure/verification exports into this directory, adapts links to the hosted layout and adds return navigation. `source_manifest.json` records source and output hashes. It never copies datasets, model weights or inference caches.
- `index.html` and `styles.css` are authored hub files. Edit these directly; do not hand-edit generated guide copies.
- QA links point to the dated source reports on GitHub. They are not a claim of final release approval. Current architecture findings were corrected during integration; earlier reviews remain historical evidence.

## Build and preview

Run from the repository root. The site copy step uses Python's standard library:

```sh
python3 scripts/build_d7_handoff_site.py
python3 scripts/check_d7_handoff_site.py
python3 -m http.server 8767 --bind 127.0.0.1 --directory docs
```

Open `http://127.0.0.1:8767/site/` and `http://127.0.0.1:8767/deliverable7/`. Check desktop/mobile layouts and guide/PDF navigation. If canonical guide Markdown changes, first run that guide's documented export builder and inspect its PDF pages; then rerun the site copy/check commands. The architecture export builder needs ReportLab and Pillow.

## Publish and verify

GitHub Pages is configured to publish `/docs` from `main`; there is no server application. Review the scoped source/website diff, merge the approved update into main, and check the Pages build/deployment for that commit. Verify the live hub, all four guide/download routes and the existing results route. If Pages has not deployed the expected commit, report the deployment as pending rather than saying it is live.

For rollback, revert only the website change in a new commit/PR after identifying the deployment that caused the problem; do not reset or force-push shared history. When reverting a merge, explicitly select the first-parent mainline (`git revert -m 1 <merge-commit>`) after reviewing its scope. Check the resulting Pages deployment and both URLs. A rollback has not been exercised as part of this integration.

## Remaining integration input

Urvi remains the website owner. A presentation video is not required for this website, as confirmed by Aakanksha on 6 December 2026. Earlier dated QA records retain the prior requirement as historical context. Stakeholder access/restore, durable validation-cache storage, final release approval and submission remain separate checklist items.

This documentation integration was requested by Aakanksha and does not itself certify final D7 acceptance. No new experiments or model runs were performed.
