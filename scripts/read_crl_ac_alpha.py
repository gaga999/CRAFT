"""Read 1M success (%) for 18 manipulation datasets from arXiv:2608.30640v1.

Use `python3 scripts/read_crl_ac_alpha.py paper.pdf > docs/data/crl_ac_alpha_fig14.csv`
(tested with pypdf 7.1.1). Extracts plot estimates from page 28, Appendix F.3
(Fig. 14), not the original per-seed tables.
"""

import argparse
import csv
import re
import sys
from statistics import mean

# Panels in row-major order with the y tick interval in percentage points.
PANELS = [
    ("cube-single-play", 50),
    ("cube-double-play", 20),
    ("cube-triple-play", 10),
    ("cube-quadruple-play", 0.2),
    ("cube-single-noisy", 50),
    ("cube-double-noisy", 20),
    ("cube-triple-noisy", 5),
    ("cube-quadruple-noisy", 0.2),
    ("puzzle-3x3-play", 20),
    ("puzzle-4x4-play", 25),
    ("puzzle-4x5-play", 10),
    ("puzzle-4x6-play", 10),
    ("puzzle-3x3-noisy", 25),
    ("puzzle-4x4-noisy", 20),
    ("puzzle-4x5-noisy", 10),
    ("puzzle-4x6-noisy", 10),
    ("scene-play", 25),
    ("scene-noisy", 20),
]
HORIZON = {"0.9843137255": 1, "0.0588235294": 3, "0.8823529412": 5}
ALPHAS = (1, 3, 10)
PATH = re.compile(
    r"([^\n]+(?:\ncs|\n/DeviceRGB cs)?)\s*\n((?:[0-9.]+ [0-9.]+ [ml]\n)+)\s*S\n"
)


def read_panels(pdf):
    from pypdf import PdfReader

    stream = PdfReader(pdf).pages[27]["/Resources"]["/XObject"]["/Im14"].get_data()
    result, ticks, curves = {}, [], {}
    for style, path in PATH.findall(stream.decode("latin-1")):
        xy = [tuple(map(float, s.split()[:2])) for s in path.splitlines()]
        if "0.6901960784 G" in style and xy[0][1] == xy[-1][1]:
            ticks.append(xy[0][1])
        if " RG" not in style or len(xy) != 11:
            continue
        name, delta = PANELS[len(result)]
        h = HORIZON[style.split(" RG")[0].split()[-3]]
        a = 10 if "1 1.65" in style else 3 if "3.7 1.6" in style else 1
        if (h, a) in curves or len(ticks) < 2 or ticks[1] <= ticks[0]:
            raise ValueError(f"Unexpected paths for {name}")
        # All 18 panels have a horizontal gridline at zero.
        scale = delta / (ticks[1] - ticks[0])
        if abs((xy[0][1] - ticks[0]) * scale) > 1:
            raise ValueError(f"Unexpected y origin for {name}")
        curves[h, a] = (xy[-1][1] - ticks[0]) * scale
        if len(curves) == 9:
            result[name] = curves
            ticks, curves = [], {}
            if len(result) == len(PANELS):
                return result
    raise ValueError("Incomplete figure, use arXiv:2608.30640v1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", help="Path to arXiv:2608.30640v1 PDF")
    data = read_panels(parser.parse_args().pdf)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "dataset",
            "H",
            "alpha_1_pct",
            "alpha_3_pct",
            "alpha_10_pct",
            "best_pct",
            "range_pp",
            "best_minus_mean_pp",
            "play3_noisy1_gap_pp",
        ]
    )
    primary = ["puzzle-3x3-noisy", "puzzle-4x4-play", "scene-play"]
    for h in (1, 3, 5):
        rows = {name: [d[h, a] for a in ALPHAS] for name, d in data.items()}
        rule = {
            name: row[1 if name.endswith("play") else 0] for name, row in rows.items()
        }
        for name, row in rows.items():
            peak = max(row)
            stats = [
                *row,
                peak,
                peak - min(row),
                peak - mean(row),
                peak - rule[name],
            ]
            out.writerow([name + "-v0", h, *(f"{v:.2f}" for v in stats)])
        for names in (primary, primary + ["puzzle-4x4-noisy"], list(rows)):
            tuned = mean(max(rows[n]) for n in names)
            shared = [mean(rows[n][i] for n in names) for i in range(3)]
            simple = mean(rule[n] for n in names)
            print(
                f"H={h} n={len(names)} best={tuned:.2f} "
                f"shared={[round(s, 2) for s in shared]} rule={simple:.2f} "
                f"gaps={tuned - max(shared):.2f}/{tuned - simple:.2f}",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
