"""Draws the 1200x630 link-preview image shown when the site is shared (src/suretick/web/social.png)."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "src" / "suretick" / "web" / "social.png"
FONT = "/System/Library/Fonts/Helvetica.ttc"
BG, INK, MUTED, BLUE, ORANGE, LINE = "#fcfcfb", "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#e4e3df"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def main() -> None:
    img = Image.new("RGB", (1200, 630), BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((72, 72, 120, 120), 11, fill=BLUE)
    d.line([(83, 104), (93, 92), (101, 99), (113, 85)], fill="white", width=5, joint="curve")
    d.text((140, 76), "SureTick", font=font(40, True), fill=INK)
    d.text((72, 180), "A market forecast that", font=font(72, True), fill=INK)
    d.text((72, 262), "knows when it stops working", font=font(72, True), fill=INK)
    d.text((72, 372), "Calibrated order book forecasts. Watch it live on Binance,", font=font(30), fill=MUTED)
    d.text((72, 414), "replay a real market, or try your own data.", font=font(30), fill=MUTED)
    # the recorded calm Bitcoin window (2 Dec 2026): coverage of the 90% promise
    d.line([(72, 480), (1128, 480)], fill=LINE, width=2)
    d.text((72, 506), "90%", font=font(64, True), fill=BLUE)
    d.text((222, 532), "coverage with SureTick", font=font(26), fill=INK)
    d.text((640, 506), "79%", font=font(64, True), fill=ORANGE)
    d.text((790, 532), "for a model that never updates", font=font(26), fill=INK)
    d.text((72, 586), "Recorded Bitcoin order books, Binance, 2 Dec 2026", font=font(20), fill=MUTED)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT, optimize=True)
    print(OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
