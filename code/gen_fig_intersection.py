"""Strict-intersection scan, separate count/budget panels; categorical M axis."""
from plot_style import *


def main():
    rows = sorted(load_data()["groups"]["intersection"], key=lambda r: r["intersection_m"])
    x = list(range(len(rows)))
    labels = [r["intersection_m"] for r in rows]
    c = new_canvas("fig_intersection", height=298)
    top = Axes(c, (38, 178, 190, 105), (-.35, len(rows)-.65), (0, 40))
    top.axes(x, [0, 10, 20, 30, 40], "", "Successful episodes (of 40)", labels, False)
    top.series(x, [r["successes"] for r in rows], BLUE, "circle")
    text(c, 42, 286, "(a)", 9, "left")
    bottom = Axes(c, (38, 44, 190, 105), (-.35, len(rows)-.65), (0, 140))
    bottom.axes(x, [0, 40, 80, 120], "Intersected tables M (discrete conditions)", "Mean retained visual tokens", labels)
    bottom.series(x, [r["mean_k"] for r in rows], GREEN, "square", filled=False)
    text(c, 42, 152, "(b)", 9, "left")
    save(c, "fig_intersection")


if __name__ == "__main__":
    main()
