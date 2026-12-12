"""Three selected tasks, ten different initial states per condition; no pooling."""
from plot_style import *


def main():
    rows = load_data()["groups"]["initialstates"]
    tasks = ["Object8", "Long4", "Long6"]
    c = new_canvas("fig_initialstates", height=212)
    ax = Axes(c, (38, 42, 190, 126), (-.55, 2.55), (0, 10))
    ax.axes([0, 1, 2], [0, 2, 4, 6, 8, 10], "Selected task", "Successful episodes (of 10)", tasks)
    for i, task in enumerate(tasks):
        pair = sorted([r for r in rows if r["scope"] == task], key=lambda r: r["intersection_m"] is not None)
        for j, r in enumerate(pair):
            center = ax.px(i + (-.18 if j == 0 else .18))
            bw, y0, y1 = 15.5, ax.py(0), ax.py(r["successes"])
            color = BLUE if j == 0 else ORANGE
            c.setStrokeColor(color)
            c.setFillColor(color if j == 0 else white)
            c.setLineWidth(1.0)
            c.rect(center-bw/2, y0, bw, y1-y0, stroke=1, fill=1)
            if j == 1 and y1 > y0:
                c.saveState()
                clip = c.beginPath()
                clip.rect(center-bw/2, y0, bw, y1-y0)
                c.clipPath(clip, stroke=0)
                c.setLineWidth(.5)
                for yy in range(int(y0)-20, int(y1)+20, 5):
                    c.line(center-bw/2, yy, center+bw/2, yy+bw)
                c.restoreState()
            text(c, center, y1+4, r["successes"], 9.5, color=color)
    legend_row(c, 40, 198, "100-token query, Top25", BLUE, "square")
    legend_row(c, 40, 185, "300-token query, M = 5", ORANGE, "square", False)
    save(c, "fig_initialstates")


if __name__ == "__main__":
    main()
