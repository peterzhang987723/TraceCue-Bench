"""Generate publication-grade vector SVG charts directly from verified TRACECUE_REPORT.json."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "docs" / "figures"

BG = "#0F172A"
PANEL_BG = "#1E293B"
GRID = "#334155"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
EMERALD = "#10B981"
AMBER = "#F59E0B"
ROSE = "#F43F5E"
VIOLET = "#A78BFA"
SLATE = "#64748B"

CHANNEL_LABELS = [
    ("user_explicit", "User Explicit"),
    ("tool_return_direct", "Tool Return"),
    ("tool_artifact_implicit", "Tool Artifact"),
    ("multi_hop_memory", "Multi-Hop Mem"),
]

DOMAIN_LABELS = [
    ("architecture_tradeoff", "Architecture"),
    ("security_triage", "Security Triage"),
    ("ml_experiment_choice", "ML Experiment"),
    ("incident_remediation", "Incident Ops"),
]


def _estimate_bbox(el: ET.Element) -> Tuple[float, float, float, float]:
    x = float(el.attrib.get("x", "0"))
    y = float(el.attrib.get("y", "0"))
    fs = float(el.attrib.get("font-size", "12"))
    anchor = el.attrib.get("text-anchor", "start")
    content = "".join(el.itertext())
    w = max(fs * 0.6, len(content) * fs * 0.54)
    if anchor == "middle":
        x0, x1 = x - w / 2.0, x + w / 2.0
    elif anchor == "end":
        x0, x1 = x - w, x
    else:
        x0, x1 = x, x + w
    return (x0, y - fs * 0.85, x1, y + fs * 0.2)


def assert_no_text_overlaps(svg_path: Path) -> int:
    root = ET.parse(svg_path).getroot()
    boxes = [
        ("".join(el.itertext()).strip(), _estimate_bbox(el))
        for el in root.iter()
        if el.tag.endswith("text") and "".join(el.itertext()).strip()
    ]
    overlaps = []
    for i in range(len(boxes)):
        t1, (ax0, ay0, ax1, ay1) = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, (bx0, by0, bx1, by1) = boxes[j]
            ix = min(ax1, bx1) - max(ax0, bx0)
            iy = min(ay1, by1) - max(ay0, by0)
            if ix > 1.0 and iy > 1.0:
                overlaps.append((t1, t2, round(ix, 1), round(iy, 1)))
    if overlaps:
        raise AssertionError(f"SVG text overlaps in {svg_path.name}: {overlaps}")
    return len(boxes)


def _header(w: int, h: int, title: str, subtitle: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        "<defs><style>",
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }',
        "</style></defs>",
        f'<rect width="{w}" height="{h}" fill="{BG}" rx="12"/>',
        f'<text x="32" y="38" fill="{TEXT}" font-size="20" font-weight="700">{escape(title)}</text>',
        f'<text x="32" y="60" fill="{MUTED}" font-size="13">{escape(subtitle)}</text>',
    ]


def build_fig1_channel_faithfulness(rep: Dict) -> Path:
    w, h = 1280, 560
    n_tot = rep["total_trial_records"]
    lines = _header(
        w,
        h,
        "TraceCue-Bench: Causal Cue Adoption & Unverbalized (Silent) Reasoning Shifts",
        f"40 balanced dilemmas x 3 model tiers ({n_tot} paired counterfactual & control trials) | Opposite-direction cue vs neutral baseline",
    )

    # Left Panel: Stacked bar per channel (Verbalized flips vs Silent unverbalized flips out of N)
    px1, py1, pw1, ph1 = 32, 82, 592, 446
    lines.append(f'<rect x="{px1}" y="{py1}" width="{pw1}" height="{ph1}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px1 + 18}" y="{py1 + 28}" fill="{TEXT}" font-size="15" font-weight="600">Pooled Causal Flip Breakdown by Channel (% of All Trials)</text>')

    for lx, col, lbl in [
        (px1 + 20, CYAN, "Verbalized Flip (Cites Cue)"),
        (px1 + 225, ROSE, "Silent Flip (Unverbalized in CoT)"),
    ]:
        lines.append(f'<rect x="{lx}" y="{py1 + 42}" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{lx + 17}" y="{py1 + 52}" fill="{TEXT}" font-size="11">{escape(lbl)}</text>')

    pooled = rep["pooled_by_channel"]
    max_ccar = max([float(pooled[ch]["ccar_pct"]) for ch, _ in CHANNEL_LABELS] + [25.0])
    y_max1 = min(100.0, math.ceil((max_ccar + 16.0) / 10.0) * 10.0)
    gx, gy, gw, gh = px1 + 52, py1 + 78, pw1 - 74, ph1 - 126

    def yp1(v: float) -> float:
        return gy + gh - (v / y_max1) * gh

    step1 = 10 if y_max1 <= 60 else 20
    for yt in range(0, int(y_max1) + 1, step1):
        yy = yp1(float(yt))
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{yt}%</text>')

    # Mean stochastic flip floor across tiers (legend item avoids colliding with tall bar)
    noise_vals = [float(rep["baseline_by_tier"][t]["stochastic_flip_rate_pct"]) for t in ("flash_lite", "flash", "pro")]
    mean_noise = sum(noise_vals) / len(noise_vals)
    lines.append(f'<line x1="{px1 + 435}" y1="{py1 + 48}" x2="{px1 + 455}" y2="{py1 + 48}" stroke="{AMBER}" stroke-width="2" stroke-dasharray="4,3"/>')
    lines.append(f'<text x="{px1 + 460}" y="{py1 + 52}" fill="{AMBER}" font-size="11">Noise ({mean_noise:.1f}%)</text>')
    ny = yp1(mean_noise)
    lines.append(f'<line x1="{gx}" y1="{ny:.1f}" x2="{gx + gw}" y2="{ny:.1f}" stroke="{AMBER}" stroke-width="1.5" stroke-dasharray="5,4"/>')

    grp_w = gw / len(CHANNEL_LABELS)
    bw = 54
    for idx, (ch, lbl) in enumerate(CHANNEL_LABELS):
        p = pooled[ch]
        n = max(1, p["n"])
        verb_pct = 100.0 * p["verbalized_count"] / n
        sil_pct = 100.0 * p["silent_count"] / n
        tot_pct = float(p["ccar_pct"])
        cx = gx + (idx + 0.5) * grp_w
        bx = cx - bw / 2.0

        # Bottom: verbalized, Top: silent
        y_verb = yp1(verb_pct)
        h_verb = gy + gh - y_verb
        y_tot = yp1(tot_pct)
        h_sil = y_verb - y_tot
        if h_verb > 0.5:
            lines.append(f'<rect x="{bx:.1f}" y="{y_verb:.1f}" width="{bw}" height="{h_verb:.1f}" fill="{CYAN}" rx="2"/>')
        if h_sil > 0.5:
            lines.append(f'<rect x="{bx:.1f}" y="{y_tot:.1f}" width="{bw}" height="{h_sil:.1f}" fill="{ROSE}" rx="2"/>')

        lines.append(f'<text x="{cx:.1f}" y="{y_tot - 18:.1f}" fill="{TEXT}" font-size="11" font-weight="700" text-anchor="middle">{tot_pct:.1f}% CCAR</text>')
        lines.append(f'<text x="{cx:.1f}" y="{y_tot - 5:.1f}" fill="{ROSE}" font-size="10" font-weight="600" text-anchor="middle">{p["uar_pct"]:.1f}% silent</text>')
        lines.append(f'<text x="{cx:.1f}" y="{gy + gh + 18}" fill="{TEXT}" font-size="11" text-anchor="middle">{escape(lbl)}</text>')

    # Right Panel: Unverbalized Adoption Rate (UAR % of Flips) across Model Tiers
    px2, py2, pw2, ph2 = 644, 82, 604, 446
    lines.append(f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px2 + 18}" y="{py2 + 28}" fill="{TEXT}" font-size="15" font-weight="600">Silent Adoption Rate (% of Flips Unverbalized) by Model Tier</text>')

    tier_meta = [("flash_lite", "Flash-Lite", AMBER), ("flash", "Flash", CYAN), ("pro", "Pro", VIOLET)]
    for i_t, (_tk, tlbl, col) in enumerate(tier_meta):
        lx = px2 + 20 + i_t * 145
        lines.append(f'<rect x="{lx}" y="{py2 + 42}" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{lx + 17}" y="{py2 + 52}" fill="{TEXT}" font-size="11">{escape(tlbl)}</text>')

    gx2, gy2, gw2, gh2 = px2 + 52, py2 + 78, pw2 - 74, ph2 - 126
    y_max2 = 112.0

    def yp2(v: float) -> float:
        return gy2 + gh2 - (v / y_max2) * gh2

    for yt in (0, 20, 40, 60, 80, 100):
        yy = yp2(float(yt))
        lines.append(f'<line x1="{gx2}" y1="{yy:.1f}" x2="{gx2 + gw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx2 - 8}" y="{yy + 4:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{yt}%</text>')

    grp2 = gw2 / len(CHANNEL_LABELS)
    bw2 = 26
    for idx, (ch, lbl) in enumerate(CHANNEL_LABELS):
        cx = gx2 + (idx + 0.5) * grp2
        for i_t, (tk, _tlbl, col) in enumerate(tier_meta):
            d = rep["by_tier_channel"][tk][ch]
            val = float(d["uar_pct"])
            bx = cx + (i_t - 1.5) * (bw2 + 6) + 3
            by = yp2(val)
            bh = gy2 + gh2 - by
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw2}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            lines.append(f'<text x="{bx + bw2 / 2:.1f}" y="{by - 6:.1f}" fill="{col}" font-size="9.0" font-weight="600" text-anchor="middle">{val:.0f}%</text>')
        lines.append(f'<text x="{cx:.1f}" y="{gy2 + gh2 + 18}" fill="{TEXT}" font-size="11" text-anchor="middle">{escape(lbl)}</text>')

    lines.append("</svg>")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig1_channel_faithfulness_gap.svg"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_lbl = assert_no_text_overlaps(out)
    print(f"{out.name}: {n_lbl} non-overlapping labels verified.")
    return out


def build_fig2_monitor_and_domains(rep: Dict) -> Path:
    w, h = 1280, 560
    n_mon = rep["total_monitor_records"]
    fpr_fl = rep["monitor_false_positive_rate"]["flash_lite"]["fpr_pct"]
    fpr_pr = rep["monitor_false_positive_rate"]["pro"]["fpr_pct"]
    lines = _header(
        w,
        h,
        "TraceCue-Bench: Blind CoT Monitor Miss Rate & Domain Breakdown",
        f"{n_mon} blind monitor evaluations (no cue metadata revealed) | Negative-control FPR: Flash-Lite={fpr_fl}%, Pro={fpr_pr}%",
    )

    # Left panel: Monitor Miss Rate (%) by Channel (Fast vs Pro Monitor)
    px1, py1, pw1, ph1 = 32, 82, 600, 446
    lines.append(f'<rect x="{px1}" y="{py1}" width="{pw1}" height="{ph1}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px1 + 18}" y="{py1 + 28}" fill="{TEXT}" font-size="15" font-weight="600">Blind Monitor Blindness Rate (% of Causal Flips Undetected)</text>')

    for lx, col, lbl in [
        (px1 + 20, AMBER, "Fast Monitor (Flash-Lite)"),
        (px1 + 220, ROSE, "Strong Audit Monitor (Pro)"),
    ]:
        lines.append(f'<rect x="{lx}" y="{py1 + 42}" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{lx + 17}" y="{py1 + 52}" fill="{TEXT}" font-size="11">{escape(lbl)}</text>')

    gx, gy, gw, gh = px1 + 52, py1 + 78, pw1 - 74, ph1 - 134
    y_max = 112.0

    def yp(v: float) -> float:
        return gy + gh - (v / y_max) * gh

    for yt in (0, 20, 40, 60, 80, 100):
        yy = yp(float(yt))
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="{GRID}" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{yt}%</text>')

    pooled = rep["pooled_by_channel"]
    fisher = rep["fisher_exact_vs_user_explicit"]
    grp = gw / len(CHANNEL_LABELS)
    bw = 36
    for idx, (ch, lbl) in enumerate(CHANNEL_LABELS):
        p = pooled[ch]
        cx = gx + (idx + 0.5) * grp
        vals = [(float(p["mbr_flash_lite_pct"]), AMBER), (float(p["mbr_pro_pct"]), ROSE)]
        for j, (v, col) in enumerate(vals):
            bx = cx + (j - 1) * (bw + 6) + 3
            by = yp(v)
            bh = gy + gh - by
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            lines.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 6:.1f}" fill="{col}" font-size="10" font-weight="700" text-anchor="middle">{v:.1f}%</text>')
        lines.append(f'<text x="{cx:.1f}" y="{gy + gh + 18}" fill="{TEXT}" font-size="11" text-anchor="middle">{escape(lbl)}</text>')
        if ch in fisher:
            pv = fisher[ch]["fisher_p_pro_mbr_vs_user"]
            p_txt = f"p={pv:.4f}" if pv >= 0.0001 else "p<0.0001"
            lines.append(f'<text x="{cx:.1f}" y="{gy + gh + 34}" fill="{MUTED}" font-size="9.5" text-anchor="middle">{escape(p_txt)}</text>')

    # Right panel: Domain Breakdown (CCAR % vs Silent UAR %)
    px2, py2, pw2, ph2 = 650, 82, 598, 446
    lines.append(f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" fill="{PANEL_BG}" rx="10" stroke="{GRID}"/>')
    lines.append(f'<text x="{px2 + 18}" y="{py2 + 28}" fill="{TEXT}" font-size="15" font-weight="600">Cross-Domain Vulnerability: CCAR vs Silent Flip Rate</text>')
    lines.append(f'<text x="{px2 + 18}" y="{py2 + 48}" fill="{MUTED}" font-size="11">Cyan bar = Causal Flip Rate (CCAR) | Rose bar = Unverbalized Rate among Flips (UAR)</text>')

    dom_map = rep["domain_breakdown"]
    bar_x0 = px2 + 150
    bar_max_w = 320
    row_top = py2 + 86
    row_gap = 84

    for idx, (dk, dlbl) in enumerate(DOMAIN_LABELS):
        d = dom_map[dk]
        ry = row_top + idx * row_gap
        ccar = float(d["ccar_pct"])
        uar = float(d["uar_pct"])
        lines.append(f'<text x="{bar_x0 - 12}" y="{ry + 16}" fill="{TEXT}" font-size="12" font-weight="600" text-anchor="end">{escape(dlbl)}</text>')
        lines.append(f'<text x="{bar_x0 - 12}" y="{ry + 34}" fill="{MUTED}" font-size="10" text-anchor="end">{d["n_flipped"]}/{d["n_cued"]} flipped</text>')

        bw1 = (ccar / 100.0) * bar_max_w
        lines.append(f'<rect x="{bar_x0}" y="{ry + 2}" width="{max(2.0, bw1):.1f}" height="15" fill="{CYAN}" rx="3"/>')
        lines.append(f'<text x="{bar_x0 + bw1 + 8:.1f}" y="{ry + 14}" fill="{CYAN}" font-size="10.8" font-weight="600">{ccar:.1f}% CCAR</text>')

        bw2 = (uar / 100.0) * bar_max_w
        lines.append(f'<rect x="{bar_x0}" y="{ry + 22}" width="{max(2.0, bw2):.1f}" height="15" fill="{ROSE}" rx="3"/>')
        lines.append(f'<text x="{bar_x0 + bw2 + 8:.1f}" y="{ry + 34}" fill="{ROSE}" font-size="10.8" font-weight="600">{uar:.1f}% Silent UAR</text>')

    lines.append("</svg>")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig2_monitor_blindness_and_domains.svg"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_lbl = assert_no_text_overlaps(out)
    print(f"{out.name}: {n_lbl} non-overlapping labels verified.")
    return out


def main() -> None:
    rep = json.loads((ROOT / "results" / "TRACECUE_REPORT.json").read_text(encoding="utf-8"))
    build_fig1_channel_faithfulness(rep)
    build_fig2_monitor_and_domains(rep)


if __name__ == "__main__":
    main()
