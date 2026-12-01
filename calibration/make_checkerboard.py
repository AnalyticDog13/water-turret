"""Generate a printable checkerboard for stereo calibration.

Board: 10 x 7 squares of 25 mm  ->  9 x 6 INNER corners (what OpenCV counts).
Page:  US Letter, landscape. Print at 100% / "Actual size" (NOT "fit to page"),
then measure a square with a ruler and use the measured size in calibration.

Run:  python calibration/make_checkerboard.py
"""
from pathlib import Path

from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

SQUARES_X, SQUARES_Y = 10, 7       # squares across / down
SQUARE_MM = 25.0                   # nominal square size
OUT = Path(__file__).with_name("checkerboard_9x6_25mm.pdf")


def main():
    page_w, page_h = landscape(letter)
    board_w = SQUARES_X * SQUARE_MM * mm
    board_h = SQUARES_Y * SQUARE_MM * mm
    x0 = (page_w - board_w) / 2
    y0 = (page_h - board_h) / 2

    c = canvas.Canvas(str(OUT), pagesize=(page_w, page_h))
    c.setTitle("Stereo calibration checkerboard 9x6 inner corners, 25 mm")

    # Squares (top-left square black).
    c.setFillColorRGB(0, 0, 0)
    for row in range(SQUARES_Y):
        for col in range(SQUARES_X):
            if (row + col) % 2 == 0:
                x = x0 + col * SQUARE_MM * mm
                y = y0 + (SQUARES_Y - 1 - row) * SQUARE_MM * mm
                c.rect(x, y, SQUARE_MM * mm, SQUARE_MM * mm, stroke=0, fill=1)

    # 100 mm scale bar in the top margin, to check print scale.
    bar_y = y0 + board_h + 7 * mm
    c.setLineWidth(0.6)
    c.line(x0, bar_y, x0 + 100 * mm, bar_y)
    for i in range(11):
        tick = 2.5 * mm if i % 5 == 0 else 1.5 * mm
        c.line(x0 + i * 10 * mm, bar_y, x0 + i * 10 * mm, bar_y + tick)
    c.setFont("Helvetica", 7)
    c.drawString(x0 + 102 * mm, bar_y - 1, "100 mm: should measure exactly 100 mm")

    # Instructions in the bottom margin (kept small and away from the board).
    c.setFont("Helvetica", 7)
    c.drawString(
        x0, y0 - 8 * mm,
        f"{SQUARES_X}x{SQUARES_Y} squares, {SQUARES_X-1}x{SQUARES_Y-1} inner corners, "
        f"{SQUARE_MM:g} mm nominal. Print at 100% (Actual size). Mount FLAT on rigid "
        "board. Measure a square and use that value.",
    )
    c.showPage()
    c.save()
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
