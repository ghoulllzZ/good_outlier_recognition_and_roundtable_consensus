"""Regenerate README figures with the dev extra and Microsoft Edge.

Run python tools/generate_showcase_assets.py from a source checkout. Set EDGE_BIN
when Edge is not on PATH or in a standard Windows installation directory.
"""

import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from req_roundtable.analysis import load_benchmark_bundle  # noqa: E402
from req_roundtable.reporting import load_run_artifact, render_html_report  # noqa: E402
from req_roundtable.ui.data import reliability_rows, treatment_rows  # noqa: E402

BENCH = ROOT / "benchmarks"
ASSETS = ROOT / "docs/assets"
NAVY, SLATE, TEAL = "#102941", "#50647a", "#04765f"
BLUE, CORAL, AMBER = "#366694", "#d46452", "#d99a30"
PALE, MINT, RULE = "#edf3f8", "#e3f6ef", "#d8e4ed"


class Plate:
    """Coordinates in points from the top left, with a shared type and color scale."""

    def __init__(self, width, height):
        self.fig = Figure(figsize=(width / 72, height / 72), dpi=200, facecolor="white")
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
        self.ax.set_axis_off()

    def text(self, x, y, s, size=11, color=NAVY, weight="normal", align="left", mono=False):
        self.ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            family="DejaVu Sans Mono" if mono else "DejaVu Sans",
            weight=weight,
        )

    def rect(self, x, y, w, h, color, radius=0):
        if w > 0 and h > 0:
            self.ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    w,
                    h,
                    boxstyle=f"round,pad=0,rounding_size={min(radius, w / 2, h / 2)}",
                    facecolor=color,
                    edgecolor="none",
                )
            )

    def badge(self, x, y, w, text, color, bg):
        self.rect(x, y, w, 36, bg, 6)
        self.text(x + w / 2, y + 18, text, 10.6, color, "bold", "center")

    def save(self, name):
        self.fig.savefig(ASSETS / name, dpi=200, metadata={"Software": "Requirements roundtable"})


def comparison(bundle):
    p = Plate(1152, 432)
    pool, outliers = bundle["candidates"], bundle["outliers"]
    full = bundle["treatments"]["full_method"]
    p.rect(700, 28, 0.8, 376, RULE)
    p.text(28, 33, "COMMON10_V2   /   DOCUMENT MEANS", 10, TEAL, "bold", mono=True)
    p.text(28, 65, "4-Treatment Precision vs. Review Burden", 21, NAVY, "bold")
    p.text(
        28,
        94,
        f"{bundle['scope']['documents']} PURE documents  ·  Higher precision and fewer issues are better.",
        11.5,
        SLATE,
    )
    for x, title in [(28, "Treatment"), (224, "Micro-precision"), (458, "Issues / document")]:
        p.text(x, 134, title, 11, SLATE, "bold")
    rows = treatment_rows(bundle)
    for i, (row, color) in enumerate(zip(rows, (TEAL, BLUE, AMBER, CORAL), strict=True)):
        y = 171 + i * 50
        if not i:
            p.rect(18, y - 22, 663, 44, MINT, 6)
        p.text(28, y, row["Treatment"], 12.6, NAVY, "bold" if not i else "normal")
        for x, field, maximum, fmt in [
            (224, "Micro-precision", 0.30, ".1%"),
            (458, "Problems/doc", 150, ".1f"),
        ]:
            value = row[field]
            p.rect(x, y - 6, 139, 12, "#dae9e6" if not i else PALE, 3)
            p.rect(x, y - 6, 139 * value / maximum, 12, color, 3)
            p.text(x + 209, y, format(value, fmt), 14, TEAL if not i else NAVY, "bold", "right")
    p.badge(
        28,
        368,
        327,
        f"{pool['reduction']:.0%} Noise Reduction ({pool['initial']} → {pool['final']})",
        TEAL,
        MINT,
    )
    p.badge(
        365,
        368,
        306,
        f"{full['issue_converged_rate']:.0%} Convergence ({full['mean_rounds_executed']:.1f} rounds)",
        BLUE,
        PALE,
    )

    p.text(730, 33, f"OUTLIER EVENTS   /   n = {outliers['total']}", 10, TEAL, "bold", mono=True)
    p.text(730, 65, "Outlier Discrimination", 21, NAVY, "bold")
    p.text(730, 94, "Ground-truth hit rate by decision and median Q", 11.5, SLATE)
    base, scale = 288, 555
    for tick in [0, 0.1, 0.2]:
        y = base - tick * scale
        p.text(762, y, f"{tick:.0%}", 10, SLATE, align="right")
        p.rect(771, y, 353, 0.8, RULE)
    for i, (key, color) in enumerate([("good", TEAL), ("uncertain", AMBER), ("bad", CORAL)]):
        stats = outliers[key]
        rate = stats["gt_hit_rate"]
        x, y = 831 + i * 117, base - rate * scale
        p.rect(x - 32, y, 64, base - y, color, 3)
        if rate == 0:
            p.rect(x - 32, y - 1, 64, 2, color)
        p.text(x, y - 17, f"{rate:.1%}", 15, NAVY, "bold", "center")
        p.text(
            x,
            309,
            f"{key.title()} ({stats['gt_hits']}/{stats['count']})",
            10.8,
            NAVY,
            "bold",
            "center",
        )
        p.text(x, 333, f"Q = {stats['median_Q']:.2f}", 11, SLATE, align="center", mono=True)
    failed = outliers["bad_hard_fail"]
    p.badge(
        730,
        368,
        394,
        f"Hard-Fail Filter: {failed['gt_hits']}/{failed['count']} False Rejections",
        "#a13e2c",
        "#fff0ec",
    )
    p.save("treatment_comparison.png")


def reliability(bundle):
    p = Plate(1008, 360)
    telemetry = bundle["reliability"]
    exceptions = telemetry["exceptions_and_retries"]
    p.text(28, 29, "ENGINEERING TELEMETRY   /   ALL HISTORICAL RUNS", 10, TEAL, "bold", mono=True)
    p.text(28, 60, "Reliability Scorecard", 22, NAVY, "bold")
    # No batch-abort counter is published. A skipped unit is not an aborted batch.
    p.text(
        28,
        89,
        f"{exceptions['caught_exceptions']} caught exceptions "
        f"({exceptions['http_429']} HTTP 429 + {exceptions['read_timeout']} read timeouts + "
        f"{exceptions['other']} other)  ·  {telemetry['online_calls']['skipped_units']} isolated skips",
        12,
        SLATE,
    )
    for x, title, align in [
        (28, "Metric", "left"),
        (243, "Success rate", "left"),
        (980, "Successful / total", "right"),
    ]:
        p.text(x, 127, title, 11, SLATE, "bold", align)
    p.rect(28, 142, 952, 0.8, RULE)
    for i, row in enumerate(reliability_rows(bundle)[:5]):
        y = 166 + i * 40
        color = [TEAL, TEAL, BLUE, BLUE, BLUE][i]
        p.text(28, y, row["Metric"], 12.8, NAVY, "bold")
        p.rect(243, y - 6, 465, 12, PALE, 5)
        p.rect(243, y - 6, 465 * row["Rate"], 12, color, 5)
        p.text(806, y, f"{row['Rate']:.2%}", 15, color, "bold", "right")
        p.text(980, y, f"({row['Count']})", 12.5, NAVY, align="right", mono=True)
    p.save("reliability_scorecard.png")


def edge_binary():
    if os.environ.get("EDGE_BIN"):
        return os.environ["EDGE_BIN"]
    for name in ("msedge", "microsoft-edge", "microsoft-edge-stable"):
        if path := shutil.which(name):
            return path
    for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        path = Path(os.environ.get(key, "")) / "Microsoft/Edge/Application/msedge.exe"
        if path.is_file():
            return str(path)
    raise FileNotFoundError("Install Microsoft Edge or set EDGE_BIN to its executable.")


def report_preview():
    run = load_run_artifact(BENCH / "showcase_runs/2009 - peppol.json")
    # Reconstruct the report's GT badge from published counts, without reading data/.
    with (BENCH / "common10_v2/doc_level_metrics_all_reports.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        (row,) = [
            r
            for r in csv.DictReader(stream)
            if r["doc_id"] == run["doc_name"] and r["treatment_key"] == run["treatment"]
        ]
    tp, fp, fn = (int(row[f"{key}_total"]) for key in ("tp", "fp", "fn"))
    if tp + fp != len(run["final_problems"]):
        raise ValueError("Snapshot and published prediction counts differ.")
    gt = {
        "micro_precision": tp / (tp + fp),
        "micro_recall": tp / (tp + fn),
        "micro_f1": 2 * tp / (2 * tp + fp + fn),
    }
    with TemporaryDirectory(dir=ASSETS, prefix="edge-") as tmp:
        root = Path(tmp)
        report = root / "report.html"
        report.write_text(render_html_report(run, gt, BENCH), encoding="utf-8")
        shot = root / "preview.png"
        cmd = [
            edge_binary(),
            "--headless=new",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-background-mode",
            "--disable-sync",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--window-size=1440,1080",
            f"--user-data-dir={root / 'profile'}",
            f"--screenshot={shot}",
            report.as_uri(),
        ]
        subprocess.run(cmd, check=True, timeout=60, capture_output=True)
        with Image.open(shot) as image:
            if image.size != (1440, 1080):
                raise ValueError(f"Unexpected Edge capture dimensions {image.size}")
            image.verify()
        shot.replace(ASSETS / "report_preview.png")


if __name__ == "__main__":
    ASSETS.mkdir(parents=True, exist_ok=True)
    bundle = load_benchmark_bundle(BENCH)
    comparison(bundle)
    reliability(bundle)
    report_preview()
