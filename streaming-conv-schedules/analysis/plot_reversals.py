"""Regenerate the README chart from graph-replay rounds. No plotting packages."""
import argparse
from statistics import median
from latency_sensitivity import BATCHES, PAIRS, read, summarize


def render():
    rows = summarize(read()["final", "graph12"], median)
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 388" width="1000" height="388" role="img" aria-labelledby="title desc">',
        '<title id="title">Kernel ranking by batch size before and after tuning</title>',
        '<desc id="desc">The original pair favors projected state at all twelve pooled batch sizes. The tuned pair favors direct history. Bars span ten observations per marker.</desc>',
        '<rect width="1000" height="388" rx="10" fill="#f7fafc"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#1c304a">',
        '<text x="27" y="33" font-size="21" font-weight="bold">Which kernel is faster?</text>',
        '<text x="27" y="58" font-size="15">Projected gain (%) on the held-out four-tap layers</text>',
        '<circle cx="670" cy="37" r="6" fill="#116591"/>',
        '<text x="685" y="42" font-size="16">Original pair</text>',
        '<rect x="820" y="31" width="12" height="12" fill="#ba4a18"/>',
        '<text x="843" y="42" font-size="16">Tuned pair</text>',
    ]

    def y(percent):
        return 180 - 6.1 * percent

    for value in (15, 10, 5, 0, -5, -10, -15, -20):
        v = y(value)
        color = "#697e91" if value == 0 else "#d7e1e7"
        items.append(f'<path d="M 62 {v} H 979" stroke="{color}" stroke-width="{1.8 if value == 0 else 1}"/>')
        items.append(f'<text x="48" y="{v+5}" text-anchor="end" font-size="14">{value}</text>')
    for i, batch in enumerate(BATCHES[4]):
        center = 101 + i * 76
        items.append(f'<text x="{center}" y="327" text-anchor="middle" font-size="15">{batch}</text>')
        for label, (direct, projected) in PAIRS.items():
            gains = [100 * (1 - times[projected] / times[direct])
                     for case, times in rows.items() if case.k == 4 and case.b == batch]
            if len(gains) != 10:
                raise ValueError("Expected two channel counts and five sessions")
            old = label == "original"
            x = center + (-8 if old else 8)
            color = "#116591" if old else "#ba4a18"
            top, mid, bottom = [y(fn(gains)) for fn in (max, median, min)]
            items.append(f'<path d="M{x} {top:.2f} V{bottom:.2f} M{x-5} {top:.2f} h10 M{x-5} {bottom:.2f} h10" stroke="{color}" stroke-width="2"/>')
            if old:
                items.append(f'<circle cx="{x}" cy="{mid:.2f}" r="5.8" fill="{color}"/>')
            else:
                items.append(f'<rect x="{x-5.5}" y="{mid-5.5:.2f}" width="11" height="11" fill="{color}"/>')
    items.append('<text x="520" y="354" text-anchor="middle" font-size="16" font-weight="bold">Batch size</text>')
    items.append('<text x="520" y="377" text-anchor="middle" font-size="14">Points show medians. Bars span the minimum to maximum over two channel counts and five sessions.</text>')
    return "\n".join(items + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Create a new SVG file. Defaults to standard output.")
    destination = parser.parse_args().output
    if destination:
        with open(destination, "x", newline="\n", encoding="utf-8") as f:
            f.write(render())
    else:
        print(render(), end="")
