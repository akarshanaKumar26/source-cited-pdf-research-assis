"""Zero-dependency SVG plot generation for preliminary P7-R5-B development results."""

from __future__ import annotations

import html
import json
from pathlib import Path


def _bar_svg(
    *,
    title: str,
    subtitle: str,
    bars: list[tuple[str, float, str]],
    y_max: float = 1.0,
    y_label: str = "Value",
) -> str:
    w, h = 640, 340
    pad_l, pad_r, pad_t, pad_b = 70, 30, 60, 60
    cw = w - pad_l - pad_r
    ch = h - pad_t - pad_b
    n = max(1, len(bars))
    slot = cw / n
    bw = min(64.0, slot * 0.62)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        (f'<text x="{pad_l}" y="26" font-family="Segoe UI, Arial, sans-serif" font-size="16" '
        f'font-weight="600" fill="#111827">{html.escape(title)}</text>'),
        (f'<text x="{pad_l}" y="44" font-family="Segoe UI, Arial, sans-serif" font-size="11" '
        f'fill="#6b7280">{html.escape(subtitle)}</text>'),
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ch}" stroke="#9ca3af"/>',
        (f'<line x1="{pad_l}" y1="{pad_t + ch}" x2="{pad_l + cw}" '
        f'y2="{pad_t + ch}" stroke="#9ca3af"/>'),
        (f'<text x="16" y="{pad_t + ch / 2}" transform="rotate(-90 16 {pad_t + ch / 2})" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#374151" '
        f'text-anchor="middle">{html.escape(y_label)}</text>'),
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = pad_t + ch * (1.0 - frac)
        val = y_max * frac
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + cw}" y2="{yy:.1f}" '
            f'stroke="#e5e7eb" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="10" fill="#6b7280" text-anchor="end">{val:.2f}</text>'
        )

    for idx, (label, val, color) in enumerate(bars):
        ratio = max(0.0, min(1.0, val / y_max)) if y_max > 0 else 0.0
        bh = ch * ratio
        bx = pad_l + idx * slot + (slot - bw) / 2.0
        by = pad_t + ch - bh
        lines.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'rx="3" fill="{color}"/>'
        )
        lines.append(
            f'<text x="{bx + bw / 2:.1f}" y="{by - 6:.1f}" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="11" '
            f'font-weight="600" fill="#111827" text-anchor="middle">{val:.3f}</text>'
        )
        lines.append(
            f'<text x="{bx + bw / 2:.1f}" y="{pad_t + ch + 20}" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#374151" '
            f'text-anchor="middle">{html.escape(label)}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def generate_development_plots(out_dir: Path) -> list[Path]:
    """Generate SVG plots in out_dir/plots from actual measured JSON outputs."""
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        groups = m.get("groups", {})
        if groups:
            cov_bars = [
                (g, float(d["abstention"]["answer_coverage"] or 0.0), "#2563eb")
                for g, d in sorted(groups.items())
            ]
            p1 = plots_dir / "answer_coverage_by_config.svg"
            p1.write_text(
                _bar_svg(
                    title="Preliminary Answer Coverage by Configuration (Dev Split)",
                    subtitle="Measured development execution; preliminary findings only",
                    bars=cov_bars,
                    y_max=1.0,
                    y_label="Answer Coverage",
                ),
                encoding="utf-8",
            )
            written.append(p1)

            abs_bars = [
                (g, float(d["abstention"]["abstention_recall"] or 0.0), "#059669")
                for g, d in sorted(groups.items())
            ]
            p2 = plots_dir / "abstention_performance.svg"
            p2.write_text(
                _bar_svg(
                    title="Preliminary Abstention Recall by Configuration (Dev Split)",
                    subtitle="Measured on eligible unanswerable dev items",
                    bars=abs_bars,
                    y_max=1.0,
                    y_label="Abstention Recall",
                ),
                encoding="utf-8",
            )
            written.append(p2)

    perf_path = out_dir / "predictions.jsonl"
    if perf_path.exists():
        by_g_lat: dict[str, list[float]] = {}
        for line in perf_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            g = obj["result"]["experiment_group"]
            val = float(obj.get("standalone_equivalent_ms", obj["result"]["total_ms"]))
            by_g_lat.setdefault(g, []).append(val)
        if by_g_lat:
            lat_bars = [
                (g, sum(vals) / len(vals), "#d97706")
                for g, vals in sorted(by_g_lat.items())
            ]
            ymax = max((v for _, v, _ in lat_bars), default=1000.0) * 1.15
            p3 = plots_dir / "end_to_end_latency_comparison.svg"
            p3.write_text(
                _bar_svg(
                    title="Mean Standalone-Equivalent Latency by Configuration (ms)",
                    subtitle="Includes shared retrieval + generation costs for C and E",
                    bars=lat_bars,
                    y_max=ymax,
                    y_label="Latency (ms)",
                ),
                encoding="utf-8",
            )
            written.append(p3)

    ret_cal_path = out_dir / "retrieval_calibration.json"
    if ret_cal_path.exists():
        rc = json.loads(ret_cal_path.read_text(encoding="utf-8"))
        rows = rc.get("results", [])
        bars: list[tuple[str, float, str]] = []
        for r in rows:
            if r["method"] == "dense":
                bars.append((f"Dense@{r['top_k']}", float(r["evidence_recall_at_k"]), "#2563eb"))
            elif r["method"] == "hybrid_rrf" and r["rrf_k"] == 60:
                bars.append(
                    (f"Hyb60@{r['top_k']}", float(r["evidence_recall_at_k"]), "#7c3aed")
                )
        if bars:
            p4 = plots_dir / "evidence_recall_by_depth.svg"
            p4.write_text(
                _bar_svg(
                    title="Preliminary Evidence Recall@k (Dense vs Hybrid RRF k=60)",
                    subtitle="Development answerable queries only",
                    bars=bars,
                    y_max=1.0,
                    y_label="Evidence Recall@k",
                ),
                encoding="utf-8",
            )
            written.append(p4)

    ver_cal_path = out_dir / "verification_calibration.json"
    if ver_cal_path.exists():
        vc = json.loads(ver_cal_path.read_text(encoding="utf-8"))
        cands = vc.get("candidates", [])
        subset = [r for r in cands if r["margin_threshold"] == 0.15 and r["contradiction_threshold"] == 0.50]
        if subset:
            vbars = [
                (
                    f"ent={r['entailment_threshold']}",
                    float(r["answer_coverage"]),
                    "#dc2626",
                )
                for r in subset
            ]
            p5 = plots_dir / "verification_threshold_tradeoffs.svg"
            p5.write_text(
                _bar_svg(
                    title="Verification Entailment Threshold vs Answer Coverage (margin=0.15)",
                    subtitle=f"Calibration status: {vc.get('status', 'unknown')}",
                    bars=vbars,
                    y_max=1.0,
                    y_label="Answer Coverage",
                ),
                encoding="utf-8",
            )
            written.append(p5)

    return written
