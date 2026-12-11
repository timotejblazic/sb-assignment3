"""Iz cmc.csv nariše vektorski graf za poročilo (zahteva paket reportlab)."""

import argparse
import csv
from pathlib import Path

from reportlab.graphics import renderPDF
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.lib.colors import HexColor


def main(detected=False):
    folder = Path(__file__).resolve().parent / "output" / ("detected_faces" if detected else "whole_images")
    curves = {}
    with (folder / "cmc.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            curves.setdefault(row["method"], []).append((int(row["rank"]), 100 * float(row["accuracy"])))

    drawing = Drawing(480, 300)
    title = "Identification with Viola-Jones face detection" if detected else "Whole-image identification"
    drawing.add(String(52, 276, title, fontName="Helvetica-Bold", fontSize=15))
    drawing.add(String(52, 254, "Correct identification (%)", fontSize=10))
    chart = LinePlot()
    chart.x, chart.y, chart.width, chart.height = 52, 56, 400, 186
    chart.data = list(curves.values())
    max_rank = max(rank for curve in curves.values() for rank, _ in curve)
    chart.xValueAxis.valueMin, chart.xValueAxis.valueMax = 1, max_rank
    chart.xValueAxis.valueSteps = [1, 5, *range(10, max_rank + 1, 10)]
    chart.yValueAxis.valueMin, chart.yValueAxis.valueMax, chart.yValueAxis.valueStep = 0, 100, 20
    chart.yValueAxis.visibleGrid = True
    chart.yValueAxis.gridStrokeColor = HexColor("#dde2e8")
    colors = ["#245397", "#ad4b15", "#17846d"]
    for i, method in enumerate(curves):
        color = HexColor(colors[i])
        chart.lines[i].strokeColor, chart.lines[i].strokeWidth = color, 1.8
        x = 70 + 128 * i
        drawing.add(Line(x, 12, x + 20, 12, strokeColor=color, strokeWidth=2))
        drawing.add(String(x + 25, 9, method, fontSize=10))
    drawing.add(chart)
    drawing.add(String(252, 29, "Rank", textAnchor="middle", fontSize=10))
    renderPDF.drawToFile(drawing, str(folder / "cmc.pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detected", action="store_true", help="Graf za zaznane obraze.")
    main(parser.parse_args().detected)
