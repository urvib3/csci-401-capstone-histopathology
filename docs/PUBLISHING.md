# Publishing the project site

The site is static HTML/CSS in `docs/` (no build step). GitHub Pages serves it from
`main` → `/docs`. The empty `docs/.nojekyll` makes Pages serve files as-is.

Live URL: https://urvib3.github.io/csci-401-capstone-histopathology/

| Path | What it is |
| --- | --- |
| `docs/index.html` | Project page (home, quick start, demo, results, guides, limitations, team) |
| `docs/site/` | Team documentation hub, guides and PDFs (built by `scripts/build_d7_handoff_site.py`; see `docs/site/README.md`) |
| `docs/assets/project/` | Page CSS and images |
| `docs/deliverable7/` | Deliverable 7 report and its figures |
| `docs/design/` | Design docs and the site design rules |

## One-time setup

GitHub repo → **Settings → Pages** → Source: *Deploy from a branch*, Branch: `main`, Folder: `/docs`.
The repo already serves `deliverable7/` this way, so this should already be set; check it once.

## Adding content

- **Guides and PDFs** live in `docs/site/` (owned by each guide's author). Link new ones from the
  *Downloads* strip in the *Guides and downloads* section of `docs/index.html`.
- **Figures**: put them in `docs/assets/project/`. Use relative paths, and give each one alt text and a caption.
- Numbers on the page must come from a file in the repo. Name that file in the `.src` line under them.

## Before publishing

1. Open `docs/index.html` locally (or `python3 -m http.server -d docs 8000`) and check it at desktop and phone width (about 375 px).
2. Check links: every relative `href`/`src` must exist under `docs/`.
3. Commit only the site files: `git add docs/ && git commit -m "Site: <what changed>"`.
4. `git push origin main`. Pages redeploys in about 1–2 minutes. The **Actions** tab shows the
   "pages build and deployment" run.
5. Open the live URL and hard-refresh it (Ctrl/Cmd+Shift+R) to skip the browser cache.

## Rollback

The site is whatever `docs/` holds on `main`, so rolling back means reverting the commit:

```bash
git log --oneline -- docs/          # find the bad commit
git revert <bad-commit>             # makes a new commit that undoes it; history is kept
git push origin main
```

To restore one file from a known-good commit instead:

```bash
git checkout <good-commit> -- docs/index.html
git commit -m "Site: restore index.html from <good-commit>"
git push origin main
```

Do not force-push `main`. If a deploy fails, the Pages run in the **Actions** tab shows the error,
and the previous version stays live until a deploy succeeds.
