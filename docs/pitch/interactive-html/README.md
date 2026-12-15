# SureTick pitch deck: the interactive HTML version

This is the first, all-black version. The main deck is now the PowerPoint file one folder up
(`../SureTick-pitch.pptx`, built in the Canva template). This one is kept because it can open the running app over
the demo slide (key **D**) and has a presenter window.

15 slides: 11 for the pitch and 4 of appendix for questions. Black, white and brushed metal; one 1920×1080 canvas that
scales to any screen. Open `index.html` in Chrome, Edge or Safari (double-click; no install, no internet needed).
To make a PDF of it, open `index.html?steps=all` in Chrome and print to PDF (background graphics on).

## Keys

| Key | What it does |
|---|---|
| → or Space | next (on slides 2 and 5 it first reveals the next part) |
| ← | back |
| **D** | **open the live app over the slide** (the real SureTick; Esc or "Back to slides" returns) |
| **P** | open the presenter window (notes, timer, next slide) on the other screen |
| N | notes at the bottom of this window (for rehearsing) |
| **S** | 3-minute version: 8 slides. Press again for the full deck |
| G | jump to any slide |
| F | full screen |

`index.html#6` opens a slide directly. `?steps=all` shows every step at once.

## The plan (about 5 minutes; S for 3)

| # | Slide | Time |
|---|---|---|
| 1 | Title | 0:10 |
| 2 | The problem and the user, and the question for the room | 0:30 |
| 3 | Evidence: what it costs (sourced) | 0:30 |
| 4 | The solution (the home screen) | 0:25 |
| 5 | How it works | 0:30 |
| 6 | **Live demo** (press D) | 1:30 |
| 7 | Before and after | 0:30 |
| 8 | Proof, and what we do not claim | 0:25 |
| 9 | What is different | 0:25 |
| 10 | Built today, and what comes next | 0:20 |
| 11 | Try it (commands for macOS/Linux Terminal and Windows PowerShell, QR codes) | 0:15 |

Every slide carries its script in the notes (press N, or P for the presenter window).

## Before you go on stage

1. Laptop plugged in, Wi-Fi on, notifications off. Open `index.html` and press F.
2. In a terminal run `suretick serve` and leave it. Open the **Live** tab in the app, press Start on Bitcoin at least 10
   minutes before your slot, then go back to the deck. (On slide 6, D opens `http://127.0.0.1:8000/`; if the app is on
   another port, type it in the box at the top of the demo screen and press Go.)
3. Press P, drag the presenter window to your laptop screen and the deck to the projector.
4. If the laptop or Wi-Fi fails: the "Use the online demo" button (no Live), the QR code on the last slide, or the PDF.

## Where every number comes from

All of it is in the repo: the README results tables, `docs/DEMO.md` and `results/`. The evidence on slide 3 is from the
Federal Reserve (FEDS note, July 2021), the SEC (2013) and Fortune (2012), and the SEC/CFTC staff report on 6 May 2010.
Do not add a number to a slide without a source. The screenshots were taken from SureTick 0.5.16 on 15 Dec 2026.

## Changing it

Plain files: `index.html` (the slides and notes), `deck.css` (the look), `deck.js` (the behaviour), `assets/` and
`fonts/` (Syne for headlines, Inter and JetBrains Mono for text). To remake the PDF, open `index.html?steps=all` in
Chrome and print to PDF at the page size it asks for with "Background graphics" on.
