# SureTick pitch deck (PowerPoint)

**`SureTick-pitch.pptx`** is the deck: 10 slides, about 5 minutes, built inside the "Black White and Metallic
Modern Pitch Deck" template (its chrome ribbons, black circle icons and road). Every slide has **speaker notes**,
**entrance animations** and a **transition**. Open it in PowerPoint and present with Slide Show.
`SureTick-pitch.pdf` is a static backup (no animations).

## What is in it

| # | Slide | Animation |
|---|---|---|
| 1 | SureTick (title, team, event) | ribbon fades in, name floats up |
| 2 | The problem: who feels it, then four steps | **one click** reveals the steps; ask the room the question here |
| 3 | What it costs: $3.3B, $440M, 2010, and our own 79% vs 90% | panels zoom in |
| 4 | How it works: forecast, two alarms, react only when it hurts | **three clicks** |
| 5 | **Live demo**: screenshot with call-outs, four buttons that open the running app | |
| 6 | Before and after (79% to 90%, 62% to 89%) and the honest cost | bars wipe in |
| 7 | Honest numbers, and what we do not claim | |
| 8 | What is different, with the live warning banner | **three clicks** |
| 9 | Today, and what comes next (the roadmap road) | the road draws itself |
| 10 | Thank you, questions, QR code to the demo | |

Transitions: Reveal (PowerPoint 2010 or newer; older programs show a fade) between content slides, fades on the first
and last. Animations play by themselves except the clicks marked above, and none takes more than about 3 seconds.

## Presenting

* **3-minute slot:** Slide Show, Custom Slide Show, **3-minute version** (7 slides: title, problem, cost, how it works,
  demo, before and after, thank you).
* **Notes:** each slide's script is in the Notes pane; use Presenter View (Slide Show, Presenter View) to see them with a timer.
* **Live demo:** on slide 5 click **OPEN THE LIVE APP** (opens `http://127.0.0.1:8000/#live`). Run `suretick serve`
  first, press Start on Bitcoin at least 10 minutes before your slot, and switch back with Alt+Tab (Cmd+Tab on a Mac).
  If your app is on another port, right-click a button, Edit Link. **ONLINE DEMO** opens the hosted site (no Live).
* The demo screenshot, the buttons and the QR code are clickable in a slide show.

## Fonts

* **Titles: Playfair Display SemiBold** and **labels: Josefin Sans SemiBold**. They stand in for the fonts the owner
  chose, **Cariles** and **CS Stroud**, which are paid Envato Elements fonts that could not be downloaded here. To use the
  real ones, download them from Envato and they can be swapped in.
* **Text: Open Sauce**, the template's own font.
* All three are embedded in the file, so PowerPoint on Windows and Mac shows them. Keynote, Google Slides and LibreOffice
  ignore embedded fonts: install the files in `fonts/` (all SIL Open Font License) before opening the deck there.

## Where every number comes from

The README results tables, `docs/DEMO.md` and `results/`. The evidence on slide 3 is from the Federal Reserve (FEDS note,
July 2021), the SEC (2013) and Fortune (2012), and the SEC/CFTC staff report on 6 May 2010. The screenshots are from
SureTick 0.5.16 on 15 Dec 2026. Do not add a number to a slide without a source.

## Before you go on stage

1. Laptop plugged in, Wi-Fi on, notifications off. Open the deck, check Presenter View on the right screen.
2. `suretick serve` running; Live started on Bitcoin 10 minutes earlier.
3. Click through once, to make sure every animation and button works on that laptop.
4. Backup: the PDF, the ONLINE DEMO button, or the QR code on the last slide.

## Also here

`interactive-html/` is the earlier all-black web version of the deck (opens the running app over the demo slide with
one key, presenter window, 3-minute mode). It does not use the template.
