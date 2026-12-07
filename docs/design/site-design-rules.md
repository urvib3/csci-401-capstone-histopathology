# Site + slides design rules (Figma → GitHub Pages)

Taken from the Puckbot site/deck (viterbimakers.usc.edu/puckbot). Use for a research project page and talk.

## Look
- White, airy, one accent. Tokens (CSS custom properties, same names in Figma):
  `--bg #ffffff · --ink #0d0f0e · --muted #6b716c · --line #e7e8e3 · --soft #f3f4f0 · --acc #2f4bff · --acc-soft #eef0ff · --hot #ff5a1f` (hot = sparingly: feedback arrows, one highlight).
- Type: Inter (headings 600–680, tracking −0.03 to −0.05em, line-height ~1.02); JetBrains Mono for eyebrows, units, labels (12–13 px).
  Page h1 `clamp(42px,6.4vw,84px)`, slide titles `clamp(40px,6.6vw,96px)`, body 16 px / 1.6.
- Radius 14–22 px for panels, 999 px for pills. Shadows soft and low. Hairline borders.
- No emojis. No gradients on more than one word. No decorative clutter.

## Content
- Titles say what the slide says, plainly ("Training pipeline", "Results on BCSS"). No drama.
- One idea per slide/section. Fewer words; a grey one-line caption under a bold name.
- Images/GIFs: no card around them. Image → bold name → grey caption. Arrows between steps.
- Group a sub-process with a dashed accent outline and a label on the border ("zoom-in" of a step).
- Diagrams: hand-built SVG with the tokens (white boxes, accent inputs, ink output), dashed animated arrows.
- Numbers only if they are real, sourced, and have units + a plain meaning; otherwise leave them out.
- Real photos: crop only, keep original colours. Stock/third-party photos: free licence + small credit.
- GIFs short and fast (≤ 1 MB, 2× speed if the motion is slow). Mock graphics must look like the real thing.

## Interaction (slides)
- One full-screen "Start" overlay (needed for sound); nothing else asks to click.
- Multi-step slides advance only on Next/arrow keys — never on a timer.
- Transitions: fade/rise .6–.9 s, easing `cubic-bezier(.2,.7,.2,1)`; respect `prefers-reduced-motion`.

## Build + hosting
- Design frames in Figma first (1440×900 for slides, 1440 wide for the page), using the tokens above.
- Then hand-write static HTML/CSS/vanilla JS in `docs/` (no build step, no framework). Map Figma colours to the CSS variables.
- GitHub Pages from `main` → `/docs`, with an empty `docs/.nojekyll`. Assets in `docs/assets/<topic>/`, relative paths.
- Check every change in a real browser screenshot (headless Chromium in a SLURM job on CARC) before pushing.
- Change only what was asked; list side effects as questions. Keep a numbered checklist. Push only when told.
