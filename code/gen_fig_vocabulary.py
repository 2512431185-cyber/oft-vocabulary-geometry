"""Vocabulary comparison: values are always loaded from copied JSON evidence."""
from plot_style import *


def main():
    rows = load_data()["groups"]["vocabulary"]
    c = new_canvas("fig_vocabulary", height=216)
    ax = Axes(c, (38, 43, 190, 118), (18.3, 36.7), (0, 40))
    caps = sorted({r["nominal_k"] for r in rows})
    ax.axes(caps, [0, 10, 20, 30, 40], "Hard-vote cap (visual tokens)", "Successful episodes (of 40)")
    specs = [(None, "Native task prompt", GRAY, "square", True, 3.1, None),
             (100, "100 distinct token IDs", BLUE, "circle", True, 2.3, [3, 2]),
             (500, "500 distinct token IDs", ORANGE, "triangle", False, 4.0, None)]
    # Draw large open triangles first. A smaller filled circle remains visible
    # when the two conditions have exactly the same x/y values; no jitter.
    for size, label, color, shape, filled, ms, dash in [specs[0], specs[2], specs[1]]:
        rr = sorted([r for r in rows if r["vocabulary_size"] == size], key=lambda r: r["nominal_k"])
        ax.series([r["nominal_k"] for r in rr], [r["successes"] for r in rr], color, shape, ms, filled, dash)
    for i, (_, label, color, shape, filled, ms, dash) in enumerate(specs):
        legend_row(c, 40, 202-i*13, label, color, shape, filled, ms, dash)
    save(c, "fig_vocabulary")


if __name__ == "__main__":
    main()
