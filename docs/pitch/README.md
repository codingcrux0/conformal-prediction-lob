# SureTick pitch deck (PowerPoint)

**`SureTick-pitch.pptx`** is the deck: 14 slides for the pitch plus 3 appendix slides for questions, built inside the
"Black White and Metallic Modern Pitch Deck" template (its chrome ribbons, black circle icons, League Spartan headings
and Open Sauce text). Every slide has **speaker notes**, **entrance animations** and a **slide transition**. Open it in
PowerPoint (Windows or Mac) and present with Slide Show. `SureTick-pitch.pdf` is a static backup (no animations).

## What is in it

| # | Slide | Animation style |
|---|---|---|
| 1 | SureTick (title) | ribbon fades in, title wipes in, logo zooms |
| 2 | The problem and the user | **click** reveals the four steps one by one |
| 3 | The question for the room | the question wipes in over the ribbon |
| 4 | The cost shows up when markets change (Fed, Knight Capital, 2010, our own 79%) | numbers zoom in, text floats up |
| 5 | The solution (the real home and live screens) | photos fade in |
| 6 | How it works | **three clicks**: forecast, two alarms, react |
| 7 | **Live demo**: screenshot with numbered call-outs and four buttons that open the running app | badges zoom in |
| 8 | Before and after (79% vs 90%, 62% vs 89%) and the honest cost | bars wipe in |
| 9 | Honest numbers, and what we do not claim | panel wipes in |
| 10 | What is different (three clicks) and the live warning banner | |
| 11 | What works today, what comes next (the roadmap road) | the road draws itself |
| 12 | The team | orbit rings fade in, avatars zoom in |
| 13 | Try it: commands for macOS/Linux Terminal and Windows PowerShell, QR codes | |
| 14 | Thank you, questions | |
| A1-A3 | How the 90% promise works; no look-ahead, speed and limits; questions we expect | |

Transitions: fade, push, wipe, "fade through black" and, in PowerPoint 2010 or newer, Reveal and Ripple on a few slides
(older programs fall back to a fade).

## Presenting

* **3-minute slot:** Slide Show, Custom Slide Show, **3-minute version** (8 slides: title, problem, question, cost,
  how it works, demo, before and after, thank you).
* **Notes:** each slide's script is in the Notes pane; use Presenter View (Slide Show, Presenter View) to see them with a timer.
* **Live demo:** on slide 7 click **OPEN THE LIVE APP** (opens `http://127.0.0.1:8000/#live`). Run `suretick serve`
  first, press Start on Bitcoin at least 10 minutes before your slot, and switch back with Alt+Tab (Cmd+Tab on a Mac).
  If your app is on another port, right-click a button, Edit Link. **ONLINE DEMO** opens the hosted site (no Live).
* The slide-5 and slide-7 screenshots, the QR codes and the buttons are all clickable in a slide show.

## Fonts

The template's fonts, **League Spartan** and **Open Sauce**, are embedded in the file, so PowerPoint on Windows and
Mac shows them correctly. Keynote, Google Slides and LibreOffice ignore embedded fonts: install the two files in
`fonts/` (both are under the SIL Open Font License) before opening the deck there. The embedded set has no `→`, `µ` or `≈`
glyphs, so the deck avoids them.

## Where every number comes from

The README results tables, `docs/DEMO.md` and `results/`. The evidence on slide 4 is from the Federal Reserve (FEDS note,
July 2021), the SEC (2013) and Fortune (2012), and the SEC/CFTC staff report on 6 May 2010. The screenshots are from
SureTick 0.5.16 on 15 Dec 2026. Do not add a number to a slide without a source.

## Before you go on stage

1. Laptop plugged in, Wi-Fi on, notifications off. Open the deck, check Presenter View on the right screen.
2. `suretick serve` running; Live started on Bitcoin 10 minutes earlier.
3. Click through once, to make sure every animation and button works on that laptop.
4. Backup: the PDF, the ONLINE DEMO button, or the QR code on slide 13.

## Also here

`interactive-html/` is the earlier all-black web version of the deck (opens the running app over the demo slide with
one key, presenter window, 3-minute mode). It does not use the template.
