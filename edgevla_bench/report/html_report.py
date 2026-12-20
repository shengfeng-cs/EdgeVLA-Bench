"""Self-contained interactive offline HTML dashboard generator for EdgeVLA-Bench.

Supports tab navigation, live table filtering & sorting, SVG bar & Pareto scatter plots,
Sim-to-Real Roofline calibration views, Flow-Matching denoising K Pareto charts,
edge chip recommendations, and synchronized side-by-side comparison GIF demos — with zero CDN dependencies.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _rel_asset(path_str: str, out_dir_abs: Path) -> str:
    gp = Path(path_str)
    try:
        return Path(os.path.relpath(gp.resolve(), out_dir_abs)).as_posix()
    except ValueError:
        return gp.as_posix()


def _svg_bar_chart(
    title: str,
    labels: List[str],
    values: List[float],
    unit: str = "",
    color: str = "#2563eb",
    colors: Optional[List[str]] = None,
    width: int = 760,
    bar_height: int = 24,
    left_pad: Optional[int] = None,
) -> str:
    if not labels:
        return ""
    vmax = max(1e-6, max(values))
    lpad = left_pad if left_pad is not None else (360 if width >= 900 else 220)
    right_pad = 90
    top_pad = 34
    gap = 8
    chart_w = max(120, width - lpad - right_pad)
    height = top_pad + len(labels) * (bar_height + gap) + 16
    rows = []
    for i, (lbl, val) in enumerate(zip(labels, values)):
        y = top_pad + i * (bar_height + gap)
        w = max(2.0, (val / vmax) * chart_w)
        bar_fill = colors[i] if (colors is not None and i < len(colors)) else color
        rows.append(
            f'<text x="{lpad - 10}" y="{y + bar_height * 0.7}" text-anchor="end" '
            f'font-size="11.5" fill="#334155">{html.escape(lbl)}</text>'
            f'<rect x="{lpad}" y="{y}" width="{w:.1f}" height="{bar_height}" rx="4" fill="{bar_fill}" opacity="0.88" />'
            f'<text x="{lpad + w + 8:.1f}" y="{y + bar_height * 0.7}" font-size="11.5" fill="#0f172a">'
            f'{val:.2f}{html.escape(unit)}</text>'
        )
    return (
        f'<svg width="100%" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
        f'style="max-width:{width}px;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;">'
        f'<text x="16" y="22" font-size="14" font-weight="600" fill="#0f172a">{html.escape(title)}</text>'
        + "".join(rows)
        + "</svg>"
    )


def _svg_scatter_plot(
    title: str,
    points: List[Tuple[float, float, str, str, str]],  # (x, y, color, short_label, tooltip)
    x_label: str,
    y_label: str,
    width: int = 920,
    height: int = 360,
    y_max_fixed: Optional[float] = None,
) -> str:
    if not points:
        return ""
    pad_l, pad_r, pad_t, pad_b = 70, 36, 42, 50
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_max = max(1e-6, max(xs) * 1.08)
    y_max = y_max_fixed if y_max_fixed is not None else max(1e-6, max(ys) * 1.12)

    grid_lines = []
    for k in range(5):
        frac = k / 4.0
        gy = pad_t + plot_h * (1.0 - frac)
        yv = y_max * frac
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3" />'
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{yv:.0f}</text>'
        )
        gx = pad_l + plot_w * frac
        xv = x_max * frac
        grid_lines.append(
            f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t + plot_h}" stroke="#f1f5f9" />'
            f'<text x="{gx:.1f}" y="{height - 26}" text-anchor="middle" font-size="11" fill="#64748b">{xv:.0f}</text>'
        )

    dots = []
    for x, y, col, lbl, tip in points:
        cx = pad_l + (x / x_max) * plot_w
        cy = pad_t + plot_h - (min(y, y_max) / y_max) * plot_h
        dots.append(
            f'<g><title>{html.escape(tip)}</title>'
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{col}" fill-opacity="0.82" stroke="#ffffff" stroke-width="1.5" />'
            + (
                f'<text x="{cx + 9:.1f}" y="{cy + 4:.1f}" font-size="10.5" fill="#1e293b">{html.escape(lbl)}</text>'
                if lbl
                else ""
            )
            + "</g>"
        )

    axes = (
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#475569" stroke-width="1.2" />'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#475569" stroke-width="1.2" />'
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{html.escape(x_label)}</text>'
        f'<text x="18" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})">{html.escape(y_label)}</text>'
    )
    return (
        f'<svg width="100%" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
        f'style="max-width:{width}px;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;">'
        f'<text x="16" y="24" font-size="14" font-weight="600" fill="#0f172a">{html.escape(title)}</text>'
        + "".join(grid_lines)
        + axes
        + "".join(dots)
        + "</svg>"
    )


def _badge(text: str) -> str:
    low = text.lower()
    if "oom" in low or "not_realtime" in low or "fail" in low or "bottleneck" in low:
        bg, fg = "#fee2e2", "#991b1b"
    elif "sync_ok" in low or "pass" in low or "success" in low:
        bg, fg = "#dcfce7", "#166534"
    elif "async" in low:
        bg, fg = "#dbeafe", "#1e40af"
    else:
        bg, fg = "#fef3c7", "#92400e"
    return (
        f'<span style="display:inline-block;padding:2px 8px;border-radius:999px;'
        f'font-size:12px;font-weight:600;background:{bg};color:{fg};">{html.escape(text)}</span>'
    )


def _short_model(repo_str: str) -> str:
    low = repo_str.lower()
    if "openvla" in low:
        return "OpenVLA-7B"
    if "pi05" in low:
        return "Pi0.5-3.5B"
    if "pi0" in low:
        return "Pi0-3.3B"
    if "smolvla" in low:
        return "SmolVLA-450M"
    if "act_aloha" in low:
        return "ACT-52M"
    return Path(repo_str).name


def _suite_color(suite_str: str) -> str:
    if suite_str == "libero_10":
        return "#4338ca"
    if "transfer_cube" in suite_str:
        return "#d97706"
    if "insertion" in suite_str:
        return "#e11d48"
    return "#0f766e"


def build_html_report(
    output_path: Path,
    roofline_data: Optional[List[Dict[str, Any]]] = None,
    quant_data: Optional[List[Dict[str, Any]]] = None,
    sim_data: Optional[List[Dict[str, Any]]] = None,
    title: str = "EdgeVLA-Bench · PC-Side Edge VLA Evaluation Report",
    calibration_data: Optional[Dict[str, Any]] = None,
    pi05_quant_data: Optional[List[Dict[str, Any]]] = None,
    denoising_data: Optional[List[Dict[str, Any]]] = None,
    demos_data: Optional[List[Dict[str, Any]]] = None,
    recommendations_data: Optional[List[Dict[str, Any]]] = None,
    cloud_backends_data: Optional[List[Dict[str, Any]]] = None,
    cloud_large_scale_data: Optional[List[Dict[str, Any]]] = None,
    openvla_latency_data: Optional[List[Dict[str, Any]]] = None,
    openvla_sim_data: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    out_dir_abs = output_path.resolve().parent
    tabs: List[Tuple[str, str, str]] = []  # (tab_id, tab_label, inner_html)

    # --- TAB 0: Overview, Pareto Scatter & Side-by-Side Visual Demos ---
    overview_parts: List[str] = []
    total_eps = sum(int(c["summary"].get("episodes_total", 0)) for c in (sim_data or []))
    cloud_eps = sum(int(c["summary"].get("episodes_total", 0)) for c in (cloud_large_scale_data or []))
    openvla_eps = sum(int(c["summary"].get("episodes_total", 0)) for c in (openvla_sim_data or []))
    denoise_eps = sum(
        int(r.get("episodes_total", 0))
        for r in (denoising_data or [])
        if r.get("source") != "reused_from_libero10_stress"
    )
    all_sim_combined = list(sim_data or []) + list(cloud_large_scale_data or []) + list(openvla_sim_data or [])
    unique_suites = sorted({c["summary"].get("suite_name", "libero_spatial") for c in all_sim_combined})
    unique_models = sorted({_short_model(c["summary"]["model_repo"]) for c in all_sim_combined})
    kpi_cards = [
        (str(len(roofline_data or [])), "Roofline Scenarios (9 Chips × 5 Models)"),
        (str(len(all_sim_combined)), "Cross-Embodiment Stress Conditions"),
        (str(total_eps + denoise_eps + cloud_eps + openvla_eps), "Physical MuJoCo Rollouts Completed"),
        (str(len(unique_models) or 0), f"Policies ({', '.join(unique_models) or 'N/A'})"),
        (str(len(unique_suites) or 0), f"Benchmarks ({', '.join(unique_suites) or 'N/A'})"),
    ]
    overview_parts.append(
        "<div class='kpi-grid'>"
        + "".join(
            f"<div class='kpi'><div class='kpi-val'>{html.escape(v)}</div><div class='kpi-lbl'>{html.escape(lbl)}</div></div>"
            for v, lbl in kpi_cards
        )
        + "</div>"
    )

    if sim_data:
        pts: List[Tuple[float, float, str, str, str]] = []
        for idx, cond in enumerate(sim_data):
            s = cond["summary"]
            m_tag = _short_model(s["model_repo"])
            suite_tag = s.get("suite_name", "libero_spatial")
            vram = float(s.get("peak_vram_mb", 0.0))
            sr_pct = float(s.get("success_rate", 0.0)) * 100.0
            # Label key Pareto-frontier points cleanly to avoid label clutter
            lbl = ""
            if s.get("latency_profile") == "fixed_0ms" and s.get("perturbation") in ("none", "heavy"):
                if s.get("quant_plan") in ("bf16", "mixed_vit16_vlm4_act8", "int4_wo_all", "fake_w4a8_all") and idx % 2 == 0:
                    lbl = f"{m_tag} {s['quant_plan'][:9]}"
            tip = (
                f"{m_tag} [{suite_tag}] | {s['quant_plan']} | {s['scheduler_mode']} | pert={s['perturbation']} "
                f"=> SR={sr_pct:.1f}%, VRAM={vram:.0f}MB, Jerk={s['mean_jerk']:.4f}"
            )
            pts.append((vram, sr_pct, _suite_color(suite_tag), lbl, tip))
        overview_parts.append(
            "<section><h2>Pareto Frontier: Peak VRAM (MB) vs Closed-Loop Success Rate (%)</h2>"
            "<p>Hover any point for exact configuration metrics. Colors: "
            "<span style='color:#0f766e;font-weight:600;'>Teal = LIBERO-Spatial</span> · "
            "<span style='color:#4338ca;font-weight:600;'>Indigo = LIBERO-Long</span> · "
            "<span style='color:#d97706;font-weight:600;'>Amber = ALOHA Transfer</span> · "
            "<span style='color:#e11d48;font-weight:600;'>Rose = ALOHA Insertion</span>.</p>"
            f"<div class='chart'>{_svg_scatter_plot('Cross-Embodiment VRAM vs Closed-Loop Success Rate (Hover for details)', pts, 'Peak GPU VRAM (MB)', 'Success Rate (%)', y_max_fixed=105.0)}</div>"
            "</section>"
        )

    if demos_data:
        demo_cards = []
        for d in demos_data:
            rel_gif = _rel_asset(d["gif"], out_dir_abs)
            demo_cards.append(
                f"<figure class='demo-card'>"
                f"<div class='demo-title'>{html.escape(d['title'])}</div>"
                f"<img src='{html.escape(rel_gif)}' alt='{html.escape(d['title'])}' />"
                f"<figcaption>{html.escape(d.get('caption', ''))}</figcaption>"
                f"</figure>"
            )
        overview_parts.append(
            "<section><h2>Side-by-Side Synchronized Visual Proofs (Matched Seeds)</h2>"
            "<p>Synchronized multi-panel animations comparing identical initial physical states across quantization plans, visual perturbations, architectures, and edge latency schedulers.</p>"
            f"<div class='demo-grid'>{''.join(demo_cards)}</div></section>"
        )

    if overview_parts:
        tabs.append(("overview", "Overview & Demos", "".join(overview_parts)))

    # --- TAB 1: Roofline & RTX 4060 Sim-to-Real Calibration ---
    rf_parts: List[str] = []
    if calibration_data and calibration_data.get("entries"):
        cal_entries = calibration_data["entries"]
        cal_sum = calibration_data.get("summary", {})
        cal_rows = []
        for e in cal_entries:
            cal_rows.append(
                "<tr>"
                f"<td><strong>{html.escape(_short_model(e['model_key']))}</strong></td>"
                f"<td><code>{html.escape(e['quant_plan'])}</code></td>"
                f"<td>{e['meas_cpu_preprocess_ms']:.1f}</td>"
                f"<td>{e['meas_vision_ms']:.1f}</td>"
                f"<td>{e['meas_vlm_ms']:.1f}</td>"
                f"<td>{e['meas_action_head_ms']:.1f} ({e['meas_per_denoise_step_ms']:.1f}/step)</td>"
                f"<td><strong>{e['meas_total_mean_ms']:.1f} / {e['meas_total_p99_ms']:.1f} ms</strong></td>"
                f"<td>{e['pred_total_mean_ms']:.1f} ms</td>"
                f"<td><code>{e['eager_overhead_ratio']:.2f}x</code></td>"
                f"<td><strong>{e['meas_peak_vram_gb']:.2f} GB</strong> vs {e['pred_total_memory_gb']:.2f} GB ({e['vram_abs_pct_err']:.1f}%)</td>"
                "</tr>"
            )
        svg_vram = _svg_bar_chart(
            "RTX 4060 Measured Peak VRAM (GB) across 52M–3.5B Models",
            [f"{_short_model(e['model_key'])} [{e['quant_plan']}]" for e in cal_entries],
            [float(e["meas_peak_vram_gb"]) for e in cal_entries],
            unit=" GB",
            color="#059669",
            width=820,
            left_pad=280,
        )
        rf_parts.append(
            "<section><h2>1A. Sim-to-Real Calibration on Local RTX 4060 Laptop (CUDA Events)</h2>"
            f"<p>{html.escape(cal_sum.get('interpretation', ''))}</p>"
            f"<div class='chart'>{svg_vram}</div>"
            "<div class='table-wrap'><table class='sortable'><thead><tr>"
            "<th>Model</th><th>Quant Plan</th><th>CPU (ms)</th><th>ViT (ms)</th><th>VLM (ms)</th>"
            "<th>Action Head (ms)</th><th>Meas Mean/p99</th><th>Roofline Pred</th><th>Eager Ratio</th><th>VRAM Meas vs Pred</th>"
            "</tr></thead><tbody>" + "".join(cal_rows) + "</tbody></table></div></section>"
        )

    if roofline_data:
        rows_html = []
        for r in roofline_data:
            fit_str = (
                f'{r["total_memory_gb"]:.2f} / {r["usable_memory_gb"]:.2f} GB'
                if r["fits_in_memory"]
                else f'OOM ({r["total_memory_gb"]:.2f} > {r["usable_memory_gb"]:.2f} GB)'
            )
            rows_html.append(
                f"<tr data-model='{html.escape(r['model_key'])}' data-hw='{html.escape(r['hardware_key'])}' data-prec='{html.escape(r['precision']['name'])}'>"
                f"<td>{html.escape(r['model_name'])}</td>"
                f"<td>{html.escape(r['hardware_name'])}</td>"
                f"<td><code>{html.escape(r['precision']['name'])}</code></td>"
                f"<td>{r['mean_total_ms']:.1f} ms</td>"
                f"<td><strong>{r['p99_total_ms']:.1f} ms</strong></td>"
                f"<td>{r['cpu_share_pct']:.1f}%</td>"
                f"<td>{html.escape(fit_str)}</td>"
                f"<td><code>{html.escape(r['dominant_bottleneck'])}</code></td>"
                f"<td>{_badge(r['deployment_verdict'])}</td>"
                "</tr>"
            )
        chart_items = roofline_data[:12]
        svg = _svg_bar_chart(
            "Roofline Predicted p99 Latency (ms) — Sample Configurations",
            [f"{r['model_key']} @ {r['hardware_key']} ({r['precision']['name']})" for r in chart_items],
            [float(r["p99_total_ms"]) for r in chart_items],
            unit=" ms",
            color="#2563eb",
            width=920,
            left_pad=380,
        )
        rf_parts.append(
            "<section><h2>1B. Analytical Roofline Hardware Matrix (VLA-Perf Model)</h2>"
            "<p>Stage-by-stage FLOPs/Bytes model with ARM CPU preprocessing share, unified memory contention, and thermal p99 tail jitter.</p>"
            f"<div class='chart'>{svg}</div>"
            "<div class='filter-bar'><input type='text' id='rfSearch' placeholder='Filter Roofline table (e.g. pi05, thor, orin, int4, OOM)...' oninput=\"filterTable('rfTable','rfSearch')\" /></div>"
            "<div class='table-wrap'><table id='rfTable' class='sortable'><thead><tr>"
            "<th>Model</th><th>Hardware</th><th>Precision</th><th>Mean Latency</th><th>p99 Latency</th>"
            "<th>CPU Share</th><th>Memory (Used/Usable)</th><th>Bottleneck</th><th>Verdict</th>"
            "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table></div></section>"
        )

    if rf_parts:
        tabs.append(("roofline", "Roofline & Calibration", "".join(rf_parts)))

    # --- TAB 2: Quantization Sensitivity (SmolVLA + Pi0.5) & Flow Matching Denoising K ---
    q_parts: List[str] = []

    def _render_quant_table(qdata: List[Dict[str, Any]], heading: str, note: str) -> str:
        rows_html = []
        for q in qdata:
            rows_html.append(
                "<tr>"
                f"<td><code>{html.escape(q['plan_name'])}</code></td>"
                f"<td>{html.escape(q['description'])}</td>"
                f"<td>{q['weight_mb_after']:.1f} MB ({q['compression_ratio']:.2f}x)</td>"
                f"<td>{q['peak_vram_mb']:.1f} MB</td>"
                f"<td>{q['mean_latency_ms']:.1f} / {q['p99_latency_ms']:.1f} ms</td>"
                f"<td><strong>{q['action_rmse']:.5f}</strong></td>"
                f"<td>{q['action_mae']:.5f}</td>"
                f"<td>{q['cosine_similarity']:.5f}</td>"
                "</tr>"
            )
        svg_err = _svg_bar_chart(
            f"{heading} — Action RMSE vs BF16 (Lower = Better)",
            [q["plan_name"] for q in qdata],
            [float(q["action_rmse"]) for q in qdata],
            unit="",
            color="#d97706",
        )
        svg_mem = _svg_bar_chart(
            f"{heading} — Peak VRAM (MB)",
            [q["plan_name"] for q in qdata],
            [float(q["peak_vram_mb"]) for q in qdata],
            unit=" MB",
            color="#059669",
        )
        return (
            f"<section><h2>{html.escape(heading)}</h2><p>{html.escape(note)}</p>"
            f"<div class='chart-grid'>{svg_err}{svg_mem}</div>"
            "<div class='table-wrap'><table class='sortable'><thead><tr>"
            "<th>Plan</th><th>Description</th><th>Weights (Ratio)</th><th>Peak VRAM</th>"
            "<th>GPU Mean / p99</th><th>Action RMSE</th><th>Action MAE</th><th>Cosine Sim</th>"
            "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table></div></section>"
        )

    if denoising_data:
        d_rows = []
        for r in denoising_data:
            d_rows.append(
                "<tr>"
                f"<td><strong>{html.escape(_short_model(r['model_key']))}</strong></td>"
                f"<td><code>K = {int(r['denoising_steps'])}</code></td>"
                f"<td><code>{html.escape(r['quant_plan'])}</code></td>"
                f"<td><strong>{r['success_rate']*100:.1f}%</strong> ({r['success_count']}/{r['episodes_total']})</td>"
                f"<td>{r['mean_steps_all']:.1f}</td>"
                f"<td>{r['mean_jerk']:.4f}</td>"
                f"<td>{r['mean_gpu_latency_ms']:.1f} ms ({r.get('gpu_speedup_vs_k10', 1.0):.2f}x)</td>"
                f"<td>{r['pred_agx_orin_ms']:.1f} ms ({r.get('orin_speedup_vs_k10', 1.0):.2f}x)</td>"
                f"<td>{r['pred_thor_t4000_ms']:.1f} ms</td>"
                "</tr>"
            )
        svg_k_sr = _svg_bar_chart(
            "Flow-Matching Denoising Steps (K) vs LIBERO-Long Success Rate (%)",
            [f"{_short_model(r['model_key'])} (K={r['denoising_steps']})" for r in denoising_data],
            [float(r["success_rate"]) * 100.0 for r in denoising_data],
            unit="%",
            colors=["#4338ca" if "pi05" in r["model_key"] else "#0f766e" for r in denoising_data],
            width=760,
            left_pad=210,
        )
        svg_k_spd = _svg_bar_chart(
            "Real RTX 4060 GPU Latency (ms) by Denoising Steps K",
            [f"{_short_model(r['model_key'])} (K={r['denoising_steps']})" for r in denoising_data],
            [float(r["mean_gpu_latency_ms"]) for r in denoising_data],
            unit=" ms",
            colors=["#dc2626" if "pi05" in r["model_key"] else "#d97706" for r in denoising_data],
            width=760,
            left_pad=210,
        )
        q_parts.append(
            "<section><h2>2A. Flow-Matching Denoising Steps (K = 10 → 1) Speed-Accuracy Pareto (LIBERO-Long)</h2>"
            "<p>Joint evaluation of mixed-precision quantization (`mixed_vit16_vlm4_act8`) and reduced ODE denoising steps across 5 long-horizon tasks (10 episodes/K).</p>"
            f"<div class='chart-grid'>{svg_k_sr}{svg_k_spd}</div>"
            "<div class='table-wrap'><table class='sortable'><thead><tr>"
            "<th>Model</th><th>Denoising Steps</th><th>Quant Plan</th><th>Success Rate</th><th>Mean Steps</th>"
            "<th>Trajectory Jerk</th><th>RTX 4060 GPU (Speedup)</th><th>AGX Orin Pred (Speedup)</th><th>Thor T4000 Pred</th>"
            "</tr></thead><tbody>" + "".join(d_rows) + "</tbody></table></div></section>"
        )

    if pi05_quant_data:
        q_parts.append(
            _render_quant_table(
                pi05_quant_data,
                "2B. Pi0.5-3.5B Per-Module Quantization Sensitivity Audit (QVLA)",
                "Zero-RAM streaming audit on RTX 4060 8GB comparing BF16 reference (5.4 GB VRAM w/ lm_head offload) against single-module and combined INT8/INT4 plans with matched Flow-Matching RNG seeds.",
            )
        )

    if quant_data:
        q_parts.append(
            _render_quant_table(
                quant_data,
                "2C. SmolVLA-450M Per-Module Quantization Sensitivity Audit (QVLA)",
                "Measured on RTX 4060 with identical Flow-Matching RNG noise across 10 quantization plans to isolate pure module sensitivity.",
            )
        )

    if q_parts:
        tabs.append(("quant", "Quantization & Denoising K", "".join(q_parts)))

    # --- TAB 3: Closed-Loop Cross-Embodiment MuJoCo Matrix (Filterable + Sortable) ---
    if sim_data:
        rows_html = []
        gif_cards = []
        bar_labels: List[str] = []
        bar_vals: List[float] = []
        bar_colors: List[str] = []

        for cond in sim_data:
            s = cond["summary"]
            m_tag = _short_model(s["model_repo"])
            suite_tag = s.get("suite_name", "libero_spatial")
            emb_tag = s.get("embodiment") or ("ALOHA 14-DoF (50Hz)" if "aloha" in suite_tag else "Franka 7-DoF (20Hz)")
            sr_cell = f"<strong>{s['success_rate']*100:.1f}%</strong> ({s['success_count']}/{s['episodes_total']})"
            if "mean_max_reward" in s and s["mean_max_reward"] is not None:
                sr_cell += f"<br/><small>maxR {s['mean_max_reward']:.2f}/4</small>"
            rows_html.append(
                "<tr>"
                f"<td><strong>{html.escape(m_tag)}</strong></td>"
                f"<td>{html.escape(emb_tag)}<br/><small><code>{html.escape(suite_tag)}</code></small></td>"
                f"<td><code>{html.escape(s['quant_plan'])}</code></td>"
                f"<td>{html.escape(s['latency_profile'])}</td>"
                f"<td><code>{html.escape(s['scheduler_mode'])}</code> (H={s['execution_horizon']})</td>"
                f"<td>{html.escape(s['perturbation'])}</td>"
                f"<td>{sr_cell}</td>"
                f"<td>{s['mean_steps_all']:.1f}</td>"
                f"<td>{s['mean_jerk']:.4f}</td>"
                f"<td>{s['mean_stall_steps']:.1f} ({s['total_underruns']})</td>"
                f"<td>{s['mean_effective_hz']:.1f} Hz</td>"
                f"<td>{s['mean_gpu_latency_ms']:.1f} / {s['p99_gpu_latency_ms']:.1f} ms</td>"
                f"<td>{s['peak_vram_mb']:.0f} MB</td>"
                "</tr>"
            )
            bar_labels.append(
                f"{m_tag} [{suite_tag}] | {s['quant_plan']} | {s['scheduler_mode']} | p={s['perturbation']}"
            )
            bar_vals.append(float(s["success_rate"]) * 100.0)
            bar_colors.append(_suite_color(suite_tag))

            eps_with_gif = [ep for ep in cond.get("episodes", []) if ep.get("gif_path")]
            if eps_with_gif:
                chosen = next((ep for ep in eps_with_gif if ep.get("success")), eps_with_gif[0])
                rel = _rel_asset(chosen["gif_path"], out_dir_abs)
                tag = "SUCCESS" if chosen["success"] else "FAIL"
                ep_model = _short_model(chosen.get("model_repo", s["model_repo"]))
                gif_cards.append(
                    f"<figure class='gif-card'><img src='{html.escape(rel)}' alt='rollout' loading='lazy' />"
                    f"<figcaption><strong>{html.escape(ep_model)}</strong> [{html.escape(suite_tag)}] | {html.escape(chosen['quant_plan'])} | "
                    f"{html.escape(chosen['scheduler_mode'])} | {html.escape(chosen['latency_profile'])} | "
                    f"{html.escape(chosen['perturbation'])} — {_badge(tag)} ({chosen['steps_completed']} steps)</figcaption></figure>"
                )

        svg_sr = _svg_bar_chart(
            "Closed-Loop MuJoCo Cross-Embodiment Success Rate (%)  [Teal: LIBERO-Spatial | Indigo: LIBERO-Long | Amber: ALOHA Transfer | Rose: ALOHA Insertion]",
            bar_labels,
            bar_vals,
            unit="%",
            colors=bar_colors,
            width=1140,
            bar_height=20,
            left_pad=460,
        )
        gif_html = (
            f"<h3>Representative Rollout Gallery (1 per condition across all embodiments)</h3>"
            f"<div class='gif-grid'>{''.join(gif_cards[:60])}</div>"
            if gif_cards
            else ""
        )
        sim_html = (
            "<section><h2>3. MuJoCo Cross-Embodiment Closed-Loop Edge Stress Test</h2>"
            "<p>Click any column header to sort, or filter live by model, suite, quantization plan, scheduler, or perturbation.</p>"
            "<div class='filter-bar'>"
            "<input type='text' id='simSearch' placeholder='Filter closed-loop table (e.g. pi05, libero_10, aloha, heavy, async_rtc)...' oninput=\"filterTable('simTable','simSearch')\" />"
            "<button class='pill-btn' onclick=\"quickFilter('simTable','simSearch','')\">All</button>"
            "<button class='pill-btn' onclick=\"quickFilter('simTable','simSearch','libero_spatial')\">LIBERO-Spatial</button>"
            "<button class='pill-btn' onclick=\"quickFilter('simTable','simSearch','libero_10')\">LIBERO-Long</button>"
            "<button class='pill-btn' onclick=\"quickFilter('simTable','simSearch','aloha')\">ALOHA 50Hz</button>"
            "<button class='pill-btn' onclick=\"quickFilter('simTable','simSearch','heavy')\">Heavy Perturb</button>"
            "</div>"
            f"<div class='chart'>{svg_sr}</div>"
            "<div class='table-wrap'><table id='simTable' class='sortable'><thead><tr>"
            "<th>Model</th><th>Embodiment / Suite</th><th>Quant Plan</th><th>Latency Profile</th><th>Scheduler</th><th>Visual Perturb</th>"
            "<th>Success Rate</th><th>Mean Steps</th><th>Trajectory Jerk</th><th>Stall Steps (Underruns)</th>"
            "<th>Eff. Hz</th><th>Real GPU Mean/p99</th><th>Peak VRAM</th>"
            "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table></div>"
            + gif_html
            + "</section>"
        )
        tabs.append(("sim", f"Closed-Loop Matrix ({len(sim_data)})", sim_html))

    # --- TAB 4: Edge Chip Recommender Prescriptions ---
    if recommendations_data:
        rec_sections = []
        for bundle in recommendations_data:
            q = bundle["query"]
            rows_r = []
            for r in bundle["recommendations"]:
                warn_html = (
                    "<ul class='warn-list'>" + "".join(f"<li>{html.escape(w)}</li>" for w in r.get("warnings", [])) + "</ul>"
                    if r.get("warnings")
                    else "<span style='color:#16a34a;'>Clean deployment margin</span>"
                )
                rows_r.append(
                    "<tr>"
                    f"<td><strong>#{r['rank']}</strong></td>"
                    f"<td><strong>{html.escape(r['hardware_name'])}</strong></td>"
                    f"<td>${r['est_price_usd']:.0f} / {r['tdp_watts']:.0f}W</td>"
                    f"<td><code>{html.escape(r['precision_key'])}</code> (K={r['denoising_steps']})</td>"
                    f"<td><strong>{r['effective_p99_with_safety_ms']:.1f} ms</strong></td>"
                    f"<td>{r['total_memory_gb']:.2f} / {r['usable_memory_gb']:.2f} GB</td>"
                    f"<td><code>{html.escape(r['recommended_scheduler'])}</code> (H={r['recommended_horizon']})</td>"
                    f"<td><strong>{r['score']:.1f}</strong></td>"
                    f"<td>{_badge(r['verdict'])}</td>"
                    f"<td style='white-space:normal;min-width:260px;'>{warn_html}</td>"
                    "</tr>"
                )
            b_str = "Unlimited" if q.get("budget_usd") is None else f"${q['budget_usd']:.0f}"
            rec_sections.append(
                f"<section><h2>Recommendation: {html.escape(q['model_name'])} @ {q['target_hz']:.0f}Hz "
                f"(K={q['denoising_steps']}, Perturb={html.escape(q['perturbation'])}, Budget={b_str})</h2>"
                "<div class='table-wrap'><table><thead><tr>"
                "<th>Rank</th><th>Edge Chip</th><th>Price / TDP</th><th>Precision</th><th>p99 × Safety</th>"
                "<th>Memory</th><th>Scheduler</th><th>Score</th><th>Verdict</th><th>Engineering Warnings</th>"
                "</tr></thead><tbody>" + "".join(rows_r) + "</tbody></table></div></section>"
            )
        tabs.append(("recommend", "Edge Chip Recommender", "".join(rec_sections)))

    # --- TAB 5: Cloud RTX 4090D Scale-Up (Fused Backends, 1,020 Wilson-CI Rollouts, OpenVLA-7B) ---
    if cloud_backends_data or cloud_large_scale_data or openvla_latency_data or openvla_sim_data:
        c_sections: List[str] = []

        if cloud_backends_data:
            b_rows: List[str] = []
            b_labels: List[str] = []
            b_ratios: List[float] = []
            b_colors: List[str] = []
            for r in cloud_backends_data:
                ratio = float(r.get("eager_overhead_ratio", 0.0))
                spd = float(r.get("speedup_vs_eager_bf16", 1.0))
                b_labels.append(str(r["label"]))
                b_ratios.append(ratio)
                b_colors.append(
                    "#16a34a" if ratio <= 1.6 else ("#2563eb" if ratio <= 4.0 else ("#d97706" if ratio <= 12.0 else "#dc2626"))
                )
                b_rows.append(
                    "<tr>"
                    f"<td><strong>{html.escape(str(r['label']))}</strong></td>"
                    f"<td><code>{html.escape(str(r['quant_plan']))}</code></td>"
                    f"<td><code>{html.escape(str(r.get('compile_mode', 'eager')))}</code></td>"
                    f"<td><strong>{float(r['meas_gpu_mean_ms']):.1f} ms</strong> / p99 {float(r['meas_gpu_p99_ms']):.1f} ms</td>"
                    f"<td><strong>{spd:.2f}×</strong></td>"
                    f"<td>{float(r['pred_gpu_mean_ms']):.1f} ms</td>"
                    f"<td><strong>{ratio:.2f}×</strong></td>"
                    f"<td>{float(r['meas_peak_vram_gb']):.2f} GB</td>"
                    f"<td>{float(r.get('action_rmse_vs_bf16', 0.0)):.5f}</td>"
                    f"<td>{float(r.get('action_cosine_vs_bf16', 1.0)):.5f}</td>"
                    "</tr>"
                )
            svg_conv = _svg_bar_chart(
                "RTX 4090D Roofline Convergence Ratio (Measured / Analytical Ideal — Lower is Closer to Silicon Roofline)",
                b_labels,
                b_ratios,
                unit="×",
                colors=b_colors,
                width=1140,
                bar_height=20,
                left_pad=360,
            )
            c_sections.append(
                "<section><h2>5A. RTX 4090D Fused Kernel &amp; torch.compile Roofline Convergence (20 Configurations)</h2>"
                "<p>Linux Triton 3.7 + CUDA Graph compilation collapses Python Eager launch overhead: "
                "<strong>ACT-52M</strong> drops from 9.7ms (2.93×) → <strong>2.8ms (0.85×, 3.44× speedup)</strong>; "
                "<strong>SmolVLA-450M</strong> drops from 321.6ms (20.44×) → <strong>56.0ms (3.56×, 5.74× speedup)</strong>; "
                "<strong>Pi0.5-3.5B</strong> drops from 232.2ms (3.32×) → <strong>96.5ms (1.38×, 2.41× speedup)</strong>. "
                "Among quantized backends, TorchAO INT4 TinyGEMM runs <strong>2.42×–4.33× faster</strong> than software-packed INT4.</p>"
                f"<div class='chart'>{svg_conv}</div>"
                "<div class='table-wrap'><table class='sortable'><thead><tr>"
                "<th>Backend Configuration</th><th>Quant Plan</th><th>Compile</th><th>Measured Mean / p99</th>"
                "<th>Speedup vs Eager</th><th>Roofline Pred</th><th>Meas / Pred Ratio</th><th>Peak VRAM</th>"
                "<th>Action RMSE</th><th>Cosine Sim</th>"
                "</tr></thead><tbody>" + "".join(b_rows) + "</tbody></table></div></section>"
            )

        if cloud_large_scale_data:
            ls_rows: List[str] = []
            ls_labels: List[str] = []
            ls_vals: List[float] = []
            ls_cols: List[str] = []
            for cond in cloud_large_scale_data:
                s = cond["summary"]
                tag = str(s.get("tag", s.get("quant_plan", "")))
                m_tag = _short_model(s["model_repo"])
                suite_tag = str(s.get("suite_name", ""))
                sr_pct = float(s["success_rate"]) * 100.0
                lo = float(s.get("sr_ci95_low", 0.0)) * 100.0
                hi = float(s.get("sr_ci95_high", 0.0)) * 100.0
                ls_labels.append(f"{tag} ({s['success_count']}/{s['episodes_total']})")
                ls_vals.append(sr_pct)
                ls_cols.append(_suite_color(suite_tag))
                ls_rows.append(
                    "<tr>"
                    f"<td><code>{html.escape(tag)}</code></td>"
                    f"<td><strong>{html.escape(m_tag)}</strong></td>"
                    f"<td><code>{html.escape(suite_tag)}</code></td>"
                    f"<td><code>{html.escape(str(s['quant_plan']))}</code></td>"
                    f"<td>K={s.get('denoising_steps', '-')}</td>"
                    f"<td><code>{html.escape(str(s['scheduler_mode']))}</code></td>"
                    f"<td><code>{html.escape(str(s['perturbation']))}</code></td>"
                    f"<td><strong>{sr_pct:.1f}%</strong> [{lo:.1f}%, {hi:.1f}%] ({s['success_count']}/{s['episodes_total']})</td>"
                    f"<td>{float(s['mean_jerk']):.4f}</td>"
                    f"<td>{float(s.get('mean_stall_steps', 0.0)):.1f}</td>"
                    f"<td>{float(s['mean_gpu_latency_ms']):.1f} ms</td>"
                    f"<td>{float(s['peak_vram_mb']):.0f} MB</td>"
                    "</tr>"
                )
            svg_ls = _svg_bar_chart(
                f"RTX 4090D High-Sample-Size Closed-Loop Success Rate ({len(cloud_large_scale_data)} Conditions · {cloud_eps} Rollouts · 30 eps/cond)",
                ls_labels,
                ls_vals,
                unit="%",
                colors=ls_cols,
                width=1140,
                bar_height=19,
                left_pad=310,
            )
            c_sections.append(
                f"<section><h2>5B. High-Sample-Size Closed-Loop Matrix with 95% Wilson CIs ({len(cloud_large_scale_data)} Conditions · {cloud_eps} Rollouts)</h2>"
                "<p>All 10 LIBERO-Long tasks (30 eps/cond) + ALOHA 50Hz (30 eps/cond) on RTX 4090D. Highlights: "
                "<strong>Pi0.5 Native Ada FP8</strong> matches <strong>Full BF16</strong> identically on clean (90.0%, 27/30) and heavy OOD (93.3%, 28/30) at -30% VRAM; "
                "<strong>Pi0.5 K=3 &amp; K=1</strong> hit <strong>100.0% [88.6%, 100.0%] (30/30)</strong>, while smaller <strong>SmolVLA-450M</strong> drops 66.7% → 60.0% → 50.0% (capacity determines ODE straightness); "
                "<strong>SmolVLA Ada FP8</strong> achieves <strong>76.7%</strong> vs naive <strong>W4A8</strong> collapse (<strong>46.7%</strong>).</p>"
                "<div class='filter-bar'>"
                "<input type='text' id='cloudSimSearch' placeholder='Filter 4090D matrix (e.g. pi05, smol, aloha, fp8, bf16, heavy, orin)...' oninput=\"filterTable('cloudSimTable','cloudSimSearch')\" />"
                "<button class='pill-btn' onclick=\"quickFilter('cloudSimTable','cloudSimSearch','')\">All</button>"
                "<button class='pill-btn' onclick=\"quickFilter('cloudSimTable','cloudSimSearch','pi05')\">Pi0.5-3.5B</button>"
                "<button class='pill-btn' onclick=\"quickFilter('cloudSimTable','cloudSimSearch','smol')\">SmolVLA-450M</button>"
                "<button class='pill-btn' onclick=\"quickFilter('cloudSimTable','cloudSimSearch','aloha')\">ALOHA 50Hz</button>"
                "<button class='pill-btn' onclick=\"quickFilter('cloudSimTable','cloudSimSearch','fp8')\">Native FP8</button>"
                "</div>"
                f"<div class='chart'>{svg_ls}</div>"
                "<div class='table-wrap'><table id='cloudSimTable' class='sortable'><thead><tr>"
                "<th>Condition Tag</th><th>Model</th><th>Suite</th><th>Quant Plan</th><th>Denoise K</th>"
                "<th>Scheduler</th><th>Perturb</th><th>Success Rate [95% Wilson CI]</th><th>Mean Jerk</th>"
                "<th>Stalls</th><th>GPU Latency</th><th>Peak VRAM</th>"
                "</tr></thead><tbody>" + "".join(ls_rows) + "</tbody></table></div></section>"
            )

        if openvla_latency_data or openvla_sim_data:
            ov_parts: List[str] = []
            if openvla_latency_data:
                ov_l_rows = []
                for r in openvla_latency_data:
                    ov_l_rows.append(
                        "<tr>"
                        f"<td><strong>{html.escape(str(r['label']))}</strong></td>"
                        f"<td><code>{html.escape(str(r['quant_plan']))}</code></td>"
                        f"<td><strong>{float(r['meas_gpu_mean_ms']):.1f} ms</strong> (p99 {float(r['meas_gpu_p99_ms']):.1f} ms)</td>"
                        f"<td><strong>{float(r['meas_hz']):.2f} Hz</strong> (H=1)</td>"
                        f"<td>{float(r['pred_gpu_mean_ms']):.1f} ms</td>"
                        f"<td><strong>{float(r['eager_overhead_ratio']):.2f}×</strong></td>"
                        f"<td>{float(r['meas_peak_vram_gb']):.2f} GB</td>"
                        f"<td>{float(r['action_rmse_vs_bf16']):.5f}</td>"
                        f"<td>{float(r['action_cosine_vs_bf16']):.5f}</td>"
                        "</tr>"
                    )
                ov_parts.append(
                    "<h3>Idle-GPU CUDA-Event Roofline Microbenchmark (OpenVLA-7B Autoregressive, H=1)</h3>"
                    "<div class='table-wrap'><table class='sortable'><thead><tr>"
                    "<th>Config</th><th>Quant Plan</th><th>Mean / p99 Latency</th><th>Action Rate</th>"
                    "<th>Roofline Pred</th><th>Meas / Pred</th><th>Peak VRAM</th><th>Action RMSE</th><th>Cosine Sim</th>"
                    "</tr></thead><tbody>" + "".join(ov_l_rows) + "</tbody></table></div>"
                )
            if openvla_sim_data:
                ov_s_rows = []
                ov_lbls = []
                ov_vals = []
                for cond in openvla_sim_data:
                    s = cond["summary"]
                    tag = str(s.get("tag", s["quant_plan"]))
                    sr_pct = float(s["success_rate"]) * 100.0
                    lo = float(s.get("sr_ci95_low", 0.0)) * 100.0
                    hi = float(s.get("sr_ci95_high", 0.0)) * 100.0
                    ov_lbls.append(f"{tag} ({s['success_count']}/{s['episodes_total']})")
                    ov_vals.append(sr_pct)
                    ov_s_rows.append(
                        "<tr>"
                        f"<td><code>{html.escape(tag)}</code></td>"
                        f"<td><code>{html.escape(str(s['quant_plan']))}</code></td>"
                        f"<td><code>{html.escape(str(s['scheduler_mode']))}</code> (H=1)</td>"
                        f"<td><code>{html.escape(str(s['perturbation']))}</code></td>"
                        f"<td><strong>{sr_pct:.1f}%</strong> [{lo:.1f}%, {hi:.1f}%] ({s['success_count']}/{s['episodes_total']})</td>"
                        f"<td>{float(s['mean_steps_all']):.1f}</td>"
                        f"<td>{float(s['mean_jerk']):.4f}</td>"
                        f"<td>{float(s.get('mean_stall_steps', 0.0)):.1f}</td>"
                        f"<td><strong>{float(s.get('mean_effective_hz', 0.0)):.2f} Hz</strong></td>"
                        f"<td>{float(s['peak_vram_mb']):.0f} MB</td>"
                        "</tr>"
                    )
                ov_parts.append(
                    f"<div class='chart'>{_svg_bar_chart('OpenVLA-7B (Autoregressive H=1) Closed-Loop LIBERO-Long Success Rate (All 10 Tasks)', ov_lbls, ov_vals, unit='%', color='#7c3aed', width=1060, bar_height=22, left_pad=280)}</div>"
                    "<div class='table-wrap'><table class='sortable'><thead><tr>"
                    "<th>Condition</th><th>Quant Plan</th><th>Scheduler</th><th>Perturb</th>"
                    "<th>Success Rate [95% Wilson CI]</th><th>Mean Steps</th><th>Mean Jerk</th>"
                    "<th>Stall Steps</th><th>Eff. Hz</th><th>Peak VRAM</th>"
                    "</tr></thead><tbody>" + "".join(ov_s_rows) + "</tbody></table></div>"
                )
            c_sections.append(
                "<section><h2>5C. 4-Architecture Cross-Paradigm Comparison: OpenVLA-7B (Autoregressive) vs Flow-Matching VLAs</h2>"
                "<p>Direct LIBERO-Long comparison of 7.54B Autoregressive <strong>OpenVLA-7B</strong> (7 discrete tokens/step, H=1) "
                "against Flow-Matching <strong>Pi0.5-3.5B</strong> and <strong>SmolVLA-450M</strong> (H=15/50 chunking) and non-VLM <strong>ACT-52M</strong>. "
                "Proves both QVLA heterogeneous precision advantage on 7B AR models (BF16 Vision + NF4 LLM is faster &amp; lower-RMSE than uniform NF4) "
                "and why H=1 AR decoding suffers severe stall/Hz collapse under edge latency compared to chunked Flow-Matching.</p>"
                + "".join(ov_parts)
                + "</section>"
            )

        tabs.append(("cloud4090d", "RTX 4090D Scale-Up & OpenVLA-7B", "".join(c_sections)))

    if not tabs:
        tabs.append(("empty", "Report", "<section><p>No experiment artifacts loaded.</p></section>"))

    nav_html = "".join(
        f"<button class='tab-btn{' active' if i == 0 else ''}' data-tab='{tid}' onclick=\"switchTab('{tid}')\">{html.escape(tlbl)}</button>"
        for i, (tid, tlbl, _) in enumerate(tabs)
    )
    panes_html = "".join(
        f"<div id='pane-{tid}' class='tab-pane{' active' if i == 0 else ''}'>{body}</div>"
        for i, (tid, _, body) in enumerate(tabs)
    )

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; line-height: 1.5; }}
  header {{ background: linear-gradient(120deg, #0f172a, #1e3a8a); color: #fff; padding: 24px 36px 18px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 23px; }}
  header p {{ margin: 0; opacity: 0.85; font-size: 13.5px; }}
  .tab-bar {{ display: flex; flex-wrap: wrap; gap: 8px; background: #ffffff; border-bottom: 1px solid #e2e8f0; padding: 10px 36px; position: sticky; top: 0; z-index: 20; box-shadow: 0 1px 4px rgba(15,23,42,0.05); }}
  .tab-btn {{ border: 1px solid #cbd5e1; background: #f8fafc; color: #334155; padding: 7px 14px; border-radius: 8px; font-size: 13px; font-weight: 600; cursor: pointer; transition: all 0.15s; }}
  .tab-btn:hover {{ background: #e2e8f0; }}
  .tab-btn.active {{ background: #1e3a8a; color: #ffffff; border-color: #1e3a8a; }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}
  main {{ max-width: 1380px; margin: 20px auto; padding: 0 24px 48px; }}
  section {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 22px 24px; margin-bottom: 22px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  h2 {{ margin-top: 0; font-size: 18px; color: #0f172a; }}
  h3 {{ font-size: 15px; color: #1e293b; margin-top: 22px; }}
  .chart {{ margin: 14px 0 18px; }}
  .chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin: 14px 0 18px; }}
  .filter-bar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 10px 0 14px; }}
  .filter-bar input {{ flex: 1; min-width: 260px; padding: 8px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13px; }}
  .pill-btn {{ padding: 6px 11px; border: 1px solid #cbd5e1; border-radius: 999px; background: #f1f5f9; color: #334155; font-size: 12px; font-weight: 600; cursor: pointer; }}
  .pill-btn:hover {{ background: #dbeafe; border-color: #93c5fd; color: #1e40af; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; white-space: nowrap; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; cursor: pointer; user-select: none; }}
  th:hover {{ background: #e2e8f0; }}
  tr:hover td {{ background: #f8fafc; }}
  code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 0 0 20px; }}
  .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.03); }}
  .kpi-val {{ font-size: 24px; font-weight: 700; color: #1e3a8a; }}
  .kpi-lbl {{ font-size: 12px; color: #475569; margin-top: 3px; }}
  .demo-grid {{ display: grid; grid-template-columns: 1fr; gap: 20px; }}
  .demo-card {{ margin: 0; border: 1px solid #cbd5e1; border-radius: 12px; overflow: hidden; background: #0f172a; }}
  .demo-title {{ padding: 10px 14px; font-size: 14px; font-weight: 600; color: #f8fafc; background: #1e293b; }}
  .demo-card img {{ width: 100%; max-width: 1120px; margin: 0 auto; display: block; }}
  .demo-card figcaption {{ padding: 10px 14px; font-size: 13px; color: #cbd5e1; background: #0f172a; }}
  .gif-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; margin-top: 16px; }}
  .gif-card {{ margin: 0; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; background: #f8fafc; }}
  .gif-card img {{ width: 100%; display: block; }}
  .gif-card figcaption {{ padding: 8px 10px; font-size: 12px; color: #334155; }}
  .warn-list {{ margin: 0; padding-left: 16px; font-size: 12px; color: #92400e; }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <p>PC-First Edge VLA Verification: Roofline Sim-to-Real Calibration · QVLA Quantization &amp; Denoising Pareto · Cross-Embodiment MuJoCo Stress Testing · Edge Chip Recommender</p>
</header>
<nav class="tab-bar">{nav_html}</nav>
<main>{panes_html}</main>
<script>
function switchTab(id) {{
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === id));
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.toggle('active', p.id === 'pane-' + id));
}}
function filterTable(tableId, inputId) {{
  const q = (document.getElementById(inputId).value || '').toLowerCase().trim();
  const terms = q ? q.split(/\\s+/) : [];
  const rows = document.querySelectorAll('#' + tableId + ' tbody tr');
  rows.forEach(tr => {{
    const txt = tr.innerText.toLowerCase();
    tr.style.display = terms.every(t => txt.includes(t)) ? '' : 'none';
  }});
}}
function quickFilter(tableId, inputId, val) {{
  document.getElementById(inputId).value = val;
  filterTable(tableId, inputId);
}}
document.querySelectorAll('table.sortable th').forEach((th, colIdx) => {{
  th.addEventListener('click', () => {{
    const tbl = th.closest('table');
    const tbody = tbl.querySelector('tbody');
    const idx = Array.from(th.parentNode.children).indexOf(th);
    const asc = th.dataset.dir !== 'asc';
    th.dataset.dir = asc ? 'asc' : 'desc';
    const rows = Array.from(tbody.querySelectorAll('tr'));
    rows.sort((a, b) => {{
      const ta = a.children[idx].innerText.trim();
      const tb = b.children[idx].innerText.trim();
      const na = parseFloat(ta.replace(/[^0-9.\\-]/g, ''));
      const nb = parseFloat(tb.replace(/[^0-9.\\-]/g, ''));
      if (!isNaN(na) && !isNaN(nb)) return asc ? na - nb : nb - na;
      return asc ? ta.localeCompare(tb) : tb.localeCompare(ta);
    }});
    rows.forEach(r => tbody.appendChild(r));
  }});
}});
</script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path


def build_report_from_files(
    output_html: Path,
    roofline_json: Optional[Path] = None,
    quant_json: Optional[Path] = None,
    sim_jsons: Optional[List[Path]] = None,
    title: str = "EdgeVLA-Bench · PC-Side Edge VLA Evaluation Report",
    calibration_json: Optional[Path] = None,
    pi05_quant_json: Optional[Path] = None,
    denoising_json: Optional[Path] = None,
    demos_json: Optional[Path] = None,
    recommendations_data: Optional[List[Dict[str, Any]]] = None,
    cloud_backends_json: Optional[Path] = None,
    cloud_large_scale_json: Optional[Path] = None,
    openvla_latency_json: Optional[Path] = None,
    openvla_sim_json: Optional[Path] = None,
) -> Path:
    r_data = json.loads(roofline_json.read_text(encoding="utf-8")) if roofline_json and roofline_json.exists() else None
    q_data = json.loads(quant_json.read_text(encoding="utf-8")) if quant_json and quant_json.exists() else None
    c_data = json.loads(calibration_json.read_text(encoding="utf-8")) if calibration_json and calibration_json.exists() else None
    pq_data = json.loads(pi05_quant_json.read_text(encoding="utf-8")) if pi05_quant_json and pi05_quant_json.exists() else None
    dn_data = json.loads(denoising_json.read_text(encoding="utf-8")) if denoising_json and denoising_json.exists() else None
    dm_data = json.loads(demos_json.read_text(encoding="utf-8")) if demos_json and demos_json.exists() else None
    cb_data = json.loads(cloud_backends_json.read_text(encoding="utf-8")) if cloud_backends_json and cloud_backends_json.exists() else None
    cls_data = json.loads(cloud_large_scale_json.read_text(encoding="utf-8")) if cloud_large_scale_json and cloud_large_scale_json.exists() else None
    ovl_data = json.loads(openvla_latency_json.read_text(encoding="utf-8")) if openvla_latency_json and openvla_latency_json.exists() else None
    ovs_data = json.loads(openvla_sim_json.read_text(encoding="utf-8")) if openvla_sim_json and openvla_sim_json.exists() else None
    s_data: List[Dict[str, Any]] = []
    for p in sim_jsons or []:
        if p.exists():
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                s_data.extend(loaded)
            else:
                s_data.append(loaded)
    return build_html_report(
        output_path=output_html,
        roofline_data=r_data,
        quant_data=q_data,
        sim_data=s_data or None,
        title=title,
        calibration_data=c_data,
        pi05_quant_data=pq_data,
        denoising_data=dn_data,
        demos_data=dm_data,
        recommendations_data=recommendations_data,
        cloud_backends_data=cb_data,
        cloud_large_scale_data=cls_data,
        openvla_latency_data=ovl_data,
        openvla_sim_data=ovs_data,
    )
