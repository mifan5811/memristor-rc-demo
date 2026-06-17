from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd


EMAIL_SUMMARY = (
    "This compact demo simulates the paper idea that multi-value nonvolatile memristor masks "
    "can enrich reservoir states and improve temporal recognition under device noise."
)


def write_html_report(path: Path, demo: dict, sweeps: pd.DataFrame) -> None:
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Multi-Value Memristor RC Report</title>
  <style>
    :root {{
      --ink: #18212b;
      --muted: #5b6775;
      --line: #dce3ea;
      --panel: #f7fafc;
      --accent: #16697a;
      --warm: #c76f35;
      --green: #27895d;
    }}
    body {{
      margin: 0;
      font-family: Inter, Segoe UI, Arial, sans-serif;
      color: var(--ink);
      background: #ffffff;
    }}
    header {{
      padding: 34px 42px 22px;
      border-bottom: 1px solid var(--line);
      background: linear-gradient(180deg, #f5fbfc, #ffffff);
    }}
    h1 {{ margin: 0 0 8px; font-size: 29px; letter-spacing: 0; }}
    h2 {{ font-size: 17px; margin: 0 0 12px; }}
    p {{ color: var(--muted); line-height: 1.55; margin: 0; }}
    main {{ padding: 28px 42px 44px; }}
    .grid {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 18px; }}
    .panel {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      background: #fff;
      overflow: hidden;
    }}
    .span-3 {{ grid-column: span 3; }}
    .span-4 {{ grid-column: span 4; }}
    .span-6 {{ grid-column: span 6; }}
    .span-8 {{ grid-column: span 8; }}
    .span-12 {{ grid-column: span 12; }}
    .metric {{ font-size: 27px; font-weight: 750; color: var(--accent); }}
    .label {{ color: var(--muted); font-size: 13px; margin-top: 5px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 8px 9px; border-bottom: 1px solid var(--line); }}
    th {{ color: var(--muted); font-weight: 650; background: var(--panel); }}
    .note {{ font-size: 13px; color: var(--muted); margin-top: 10px; }}
    @media (max-width: 900px) {{
      .span-3, .span-4, .span-6, .span-8 {{ grid-column: span 12; }}
      header, main {{ padding-left: 20px; padding-right: 20px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Multi-Value Memristor Reservoir Computing Explorer</h1>
    <p>{escape(EMAIL_SUMMARY)}</p>
  </header>
  <main>
    <section class="grid">
      <div class="panel span-3"><div class="metric">{demo['accuracy']:.1%}</div><div class="label">test accuracy</div></div>
      <div class="panel span-3"><div class="metric">{demo['mask_label']}</div><div class="label">temporal mask</div></div>
      <div class="panel span-3"><div class="metric">{demo['reservoir_size']}</div><div class="label">reservoir nodes</div></div>
      <div class="panel span-3"><div class="metric">{'public' if demo['is_public_real_data'] else 'fallback'}</div><div class="label">data source</div></div>

      <div class="panel span-12">
        <h2>Project flow</h2>
        {flow_svg(width=1040, height=190)}
      </div>

      <div class="panel span-6">
        <h2>Input series: {escape(demo['sample_label'])}</h2>
        {series_to_svg(demo['sample_series'], width=650, height=220)}
      </div>
      <div class="panel span-6">
        <h2>Nonvolatile memristor mask preview</h2>
        {matrix_to_svg(demo['mask_preview'], width=650, height=220)}
      </div>
      <div class="panel span-8">
        <h2>Volatile reservoir state heatmap</h2>
        {matrix_to_svg(demo['sample_state'], width=860, height=300)}
      </div>
      <div class="panel span-4">
        <h2>Paper connection</h2>
        {paper_connection_html(demo)}
      </div>
      <div class="panel span-12">
        <h2>Paper-style result panels</h2>
        {paper_style_results_html(demo, sweeps)}
        <h2>Three compact sweeps</h2>
        {sweep_charts_html(sweeps)}
        {dataframe_html(sweeps)}
        <p class="note">All values are software-level behavioral simulations for idea communication, not physical device measurements.</p>
      </div>
    </section>
  </main>
</body>
</html>"""
    path.write_text(html, encoding="utf-8")


def paper_connection_html(demo: dict) -> str:
    return f"""
<p><b>Dataset.</b> {escape(demo['dataset_source'])}. {escape(demo['dataset_notes'])}</p>
<p style="margin-top:10px"><b>Nonvolatile mask.</b> Programmable binary / ternary / multi-level conductance states map the temporal input into richer channels.</p>
<p style="margin-top:10px"><b>Volatile reservoir.</b> Leaky nonlinear state update models short-term memory in biomemristor synapses.</p>
<p style="margin-top:10px"><b>Readout.</b> Only a ridge classifier is trained, matching the low-cost RC idea.</p>
"""


def flow_svg(width: int = 960, height: int = 180) -> str:
    labels = [
        ("Public ECG data", "ECG5000 / fallback"),
        ("Temporal mask", "2 / 3 / 4 / 8 levels"),
        ("Memristor noise", "conductance variation"),
        ("Volatile reservoir", "nonlinear memory"),
        ("Ridge readout", "classification"),
    ]
    box_w = 166
    gap = (width - 2 * 24 - len(labels) * box_w) / (len(labels) - 1)
    y = 46
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">']
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#fbfcfd"/>')
    for i, (title, subtitle) in enumerate(labels):
        x = 24 + i * (box_w + gap)
        parts.append(f'<rect x="{x:.1f}" y="{y}" width="{box_w}" height="78" rx="8" fill="#ffffff" stroke="#dce3ea"/>')
        parts.append(f'<text x="{x + box_w / 2:.1f}" y="{y + 31}" text-anchor="middle" font-size="14" font-weight="650" fill="#18212b">{escape(title)}</text>')
        parts.append(f'<text x="{x + box_w / 2:.1f}" y="{y + 54}" text-anchor="middle" font-size="11" fill="#5b6775">{escape(subtitle)}</text>')
        if i < len(labels) - 1:
            x1 = x + box_w
            x2 = x + box_w + gap
            cy = y + 39
            parts.append(f'<line x1="{x1:.1f}" y1="{cy}" x2="{x2 - 8:.1f}" y2="{cy}" stroke="#16697a" stroke-width="2"/>')
            parts.append(f'<polygon points="{x2 - 8:.1f},{cy - 5} {x2:.1f},{cy} {x2 - 8:.1f},{cy + 5}" fill="#16697a"/>')
    parts.append("</svg>")
    return "".join(parts)


def paper_style_results_html(demo: dict, sweeps: pd.DataFrame) -> str:
    mask_df = sweeps[sweeps["sweep"] == "mask_levels"]
    noise_df = sweeps[sweeps["sweep"] == "read_noise"]
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px;margin-bottom:16px">'
        f'<div class="panel"><h2>(a) Mask-level recognition accuracy</h2>{bar_chart_svg(mask_df, width=380, height=240)}</div>'
        f'<div class="panel"><h2>(b) Noise robustness</h2>{sweep_chart_svg(noise_df, "read noise", width=380, height=240)}</div>'
        f'<div class="panel"><h2>(c) Confusion matrix</h2>{confusion_matrix_svg(demo["confusion_matrix"], demo["class_names"], width=380, height=240)}</div>'
        "</div>"
    )


def series_to_svg(series: np.ndarray, width: int = 640, height: int = 220) -> str:
    values = np.asarray(series, dtype=float)
    pad = 22
    x = np.linspace(pad, width - pad, len(values))
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo if hi > lo else 1.0
    y = height - pad - (values - lo) / span * (height - 2 * pad)
    points = " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(x, y))
    return f"""
<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">
  <rect x="0" y="0" width="{width}" height="{height}" fill="#fbfcfd"/>
  <line x1="{pad}" y1="{height / 2:.1f}" x2="{width - pad}" y2="{height / 2:.1f}" stroke="#dce3ea"/>
  <polyline points="{points}" fill="none" stroke="#16697a" stroke-width="2.4"/>
</svg>"""


def matrix_to_svg(matrix: np.ndarray, width: int = 640, height: int = 260) -> str:
    mat = np.asarray(matrix, dtype=float)
    rows, cols = mat.shape
    cell_w = width / cols
    cell_h = height / rows
    max_abs = float(np.max(np.abs(mat))) or 1.0
    rects = []
    for r in range(rows):
        for c in range(cols):
            color = _diverging_color(mat[r, c] / max_abs)
            rects.append(
                f'<rect x="{c * cell_w:.2f}" y="{r * cell_h:.2f}" width="{cell_w + 0.4:.2f}" '
                f'height="{cell_h + 0.4:.2f}" fill="{color}"/>'
            )
    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">{"".join(rects)}</svg>'


def bar_chart_svg(df: pd.DataFrame, width: int = 360, height: int = 220) -> str:
    labels = df["value"].astype(str).to_list()
    acc = df["accuracy"].astype(float).to_numpy()
    pad_l, pad_r, pad_t, pad_b = 42, 16, 18, 40
    chart_w = width - pad_l - pad_r
    chart_h = height - pad_t - pad_b
    bar_gap = 14
    bar_w = (chart_w - bar_gap * (len(acc) - 1)) / max(1, len(acc))
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">']
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>')
    for tick in (0.25, 0.50, 0.75, 1.00):
        y = pad_t + (1.0 - tick) * chart_h
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#edf1f4"/>')
        parts.append(f'<text x="8" y="{y + 4:.1f}" font-size="10" fill="#5b6775">{tick:.2f}</text>')
    for i, (label, a) in enumerate(zip(labels, acc)):
        x = pad_l + i * (bar_w + bar_gap)
        h = a * chart_h
        y = pad_t + chart_h - h
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="4" fill="#16697a"/>')
        parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" font-size="10" fill="#18212b">{a:.2f}</text>')
        parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{height - 15}" text-anchor="middle" font-size="10" fill="#5b6775">{escape(label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def confusion_matrix_svg(matrix: np.ndarray, labels: tuple[str, ...], width: int = 360, height: int = 220) -> str:
    mat = np.asarray(matrix, dtype=float)
    n = mat.shape[0]
    pad_l, pad_t = 54, 20
    size = min(width - pad_l - 12, height - pad_t - 28)
    cell = size / n
    max_val = float(mat.max()) or 1.0
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">']
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>')
    for r in range(n):
        for c in range(n):
            intensity = mat[r, c] / max_val
            color = _single_color(intensity)
            x = pad_l + c * cell
            y = pad_t + r * cell
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell:.1f}" height="{cell:.1f}" fill="{color}" stroke="#ffffff"/>')
            parts.append(f'<text x="{x + cell / 2:.1f}" y="{y + cell / 2 + 4:.1f}" text-anchor="middle" font-size="10" fill="#18212b">{int(mat[r, c])}</text>')
    for i, label in enumerate(labels):
        short = str(label).replace("class_", "c")
        parts.append(f'<text x="{pad_l + i * cell + cell / 2:.1f}" y="{height - 8}" text-anchor="middle" font-size="9" fill="#5b6775">{escape(short)}</text>')
        parts.append(f'<text x="4" y="{pad_t + i * cell + cell / 2 + 4:.1f}" font-size="9" fill="#5b6775">{escape(short)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def dataframe_html(df: pd.DataFrame) -> str:
    headers = "".join(f"<th>{escape(str(col))}</th>" for col in df.columns)
    body_rows = []
    for _, row in df.iterrows():
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def sweep_charts_html(df: pd.DataFrame) -> str:
    charts = []
    for sweep in ("mask_levels", "read_noise", "reservoir_size"):
        subset = df[df["sweep"] == sweep]
        if not subset.empty:
            charts.append(f'<div class="panel">{sweep_chart_svg(subset, sweep.replace("_", " "))}</div>')
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));'
        'gap:12px;margin-bottom:16px">'
        + "".join(charts)
        + "</div>"
    )


def sweep_chart_svg(df: pd.DataFrame, title: str, width: int = 360, height: int = 210) -> str:
    values = df["value"].astype(str).to_list()
    acc = df["accuracy"].astype(float).to_numpy()
    pad_l, pad_r, pad_t, pad_b = 42, 16, 30, 42
    chart_h = height - pad_t - pad_b
    n = max(1, len(acc))
    xs = np.linspace(pad_l, width - pad_r, n)
    ys = pad_t + (1.0 - acc) * chart_h
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    dots = []
    labels = []
    for x, y, label, a in zip(xs, ys, values, acc):
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#16697a"/>')
        labels.append(
            f'<text x="{x:.1f}" y="{height - 16}" text-anchor="middle" font-size="10" fill="#5b6775">{escape(label)}</text>'
        )
        labels.append(
            f'<text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="10" fill="#18212b">{a:.2f}</text>'
        )
    grid = []
    for tick in (0.25, 0.50, 0.75, 1.00):
        y = pad_t + (1.0 - tick) * chart_h
        grid.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#edf1f4"/>')
        grid.append(f'<text x="8" y="{y + 4:.1f}" font-size="10" fill="#5b6775">{tick:.2f}</text>')
    return f"""
<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">
  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>
  <text x="{pad_l}" y="18" font-size="13" font-weight="650" fill="#18212b">{escape(title)}</text>
  {''.join(grid)}
  <polyline points="{points}" fill="none" stroke="#c76f35" stroke-width="2.2"/>
  {''.join(dots)}
  {''.join(labels)}
</svg>"""


def _diverging_color(value: float) -> str:
    value = float(np.clip(value, -1.0, 1.0))
    if value >= 0:
        base = np.array([39, 137, 93])
    else:
        base = np.array([199, 111, 53])
    neutral = np.array([242, 245, 247])
    rgb = neutral * (1 - abs(value)) + base * abs(value)
    return "#{:02x}{:02x}{:02x}".format(*rgb.astype(int))


def _single_color(value: float) -> str:
    value = float(np.clip(value, 0.0, 1.0))
    neutral = np.array([242, 245, 247])
    base = np.array([22, 105, 122])
    rgb = neutral * (1 - value) + base * value
    return "#{:02x}{:02x}{:02x}".format(*rgb.astype(int))
