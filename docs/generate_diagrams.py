#!/usr/bin/env python3
"""Generate standalone Keynote/Raschka-style SVG architecture diagrams for AIMO-3.

Pure Python standard library (zero external dependencies). Outputs:
  - docs/diagrams/tir_inference_pipeline.svg
  - docs/diagrams/qlora_distillation_workflow.svg

Run:
  python3 docs/generate_diagrams.py
"""

from __future__ import annotations

import html
import math
import pathlib
from typing import Iterable, List, Optional, Sequence, Tuple


FONT_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"

PALETTE = {
    "io":        ("#E8F1FD", "#3B82F6", "#0F172A"),  # Soft sky blue (inputs / outputs)
    "norm":      ("#FEF3C7", "#D97706", "#78350F"),  # Thin warm amber
    "attn":      ("#D9F5EE", "#0D9488", "#0F172A"),  # Soft teal (Jupyter sandbox / verification / voting)
    "ffn":       ("#E8EAFC", "#4F46E5", "#0F172A"),  # Soft indigo (GPT-OSS 120B MoE)
    "accent":    ("#F1E8FF", "#7C3AED", "#2E1065"),  # Soft lavender (entropy / QLoRA)
    "highlight": ("#FFEDD5", "#EA580C", "#431407"),  # Soft peach (routing / budget / early stop / merge)
    "green":     ("#DCFCE7", "#16A34A", "#14532D"),  # Soft mint
    "rose":      ("#FFE4E6", "#E11D48", "#881337"),  # Soft rose
    "slate":     ("#EEF2F6", "#475569", "#0F172A"),  # Neutral slate (vLLM / artifacts)
    "container": ("#F8FAFC", "#CBD5E1", "#475569"),
    "white":     ("#FFFFFF", "#CBD5E1", "#0F172A"),
}

ARROW_MARKERS = {
    "arrow":       "#334155",
    "arrowTeal":   "#0D9488",
    "arrowPurple": "#7C3AED",
    "arrowOrange": "#EA580C",
    "arrowBlue":   "#3B82F6",
    "arrowGreen":  "#16A34A",
}


class SVGCanvas:
    """Minimal pure-Python vector canvas for Keynote/Raschka-style diagrams."""

    def __init__(self, width: int, height: int, bg_rx: int = 16):
        self.width = int(width)
        self.height = int(height)
        self.bg_rx = int(bg_rx)
        self.elements: List[str] = []

    def add(self, snippet: str) -> None:
        self.elements.append(snippet)

    def header(
        self,
        title: str,
        subtitle: Optional[str] = None,
        x: float = 32,
        y: float = 34,
    ) -> None:
        self.text(x, y, title, size=17.5, weight=700, color="#0F172A", anchor="start")
        if subtitle:
            self.text(x, y + 22, subtitle, size=11.5, weight=500, color="#64748B", anchor="start")

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 13,
        weight: int = 600,
        color: str = "#0F172A",
        anchor: str = "middle",
    ) -> None:
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'dominant-baseline="central" font-family="{FONT_STACK}" '
            f'font-size="{size}" font-weight="{weight}" fill="{color}">'
            f'{html.escape(content)}</text>'
        )

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        style: str = "slate",
        sublabel: Optional[str] = None,
        rx: float = 8,
        font_size: float = 12.2,
        stroke_width: float = 1.5,
        dashed: bool = False,
        shadow: bool = True,
    ) -> Tuple[float, float, float, float]:
        fill, stroke, fg = PALETTE[style]
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        filt = ' filter="url(#softShadow)"' if shadow else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_width}"{dash}{filt}/>'
        )
        cx = x + w / 2.0
        if sublabel:
            self.text(cx, y + h * 0.36, label, size=font_size, weight=600, color=fg)
            self.text(cx, y + h * 0.71, sublabel, size=font_size - 2.2, weight=500, color="#64748B")
        else:
            self.text(cx, y + h / 2.0, label, size=font_size, weight=600, color=fg)
        return (x, y, w, h)

    def multiline_card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: Sequence[str],
        style: str = "white",
        rx: float = 8,
        dashed: bool = False,
    ) -> None:
        fill, stroke, fg = PALETTE[style]
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{dash} filter="url(#softShadow)"/>'
        )
        self.text(x + 12, y + 18, title, size=11.2, weight=700, color=fg, anchor="start")
        for idx, line in enumerate(lines):
            self.text(x + 12, y + 38 + idx * 16.5, line, size=10.0, weight=500, color="#475569", anchor="start")

    def container(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: Optional[str] = None,
        badge: Optional[str] = None,
        fill: str = "#F8FAFC",
        stroke: str = "#CBD5E1",
        rx: float = 12,
        dashed: bool = False,
        title_color: str = "#475569",
    ) -> Tuple[float, float, float, float]:
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{dash}/>'
        )
        if title:
            self.text(x + 12, y + 16, title, size=11, weight=700, color=title_color, anchor="start")
        if badge:
            bw = max(36, len(badge) * 6.5 + 16)
            bx = x + w - bw - 10
            by = y + 6
            self.add(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="20" '
                f'rx="10" fill="#FFFFFF" stroke="{stroke}" stroke-width="1.2"/>'
            )
            self.text(bx + bw / 2.0, by + 10, badge, size=10.0, weight=700, color=title_color)
        return (x, y, w, h)

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#334155",
        width: float = 1.6,
        dashed: bool = False,
        marker: Optional[str] = "arrow",
    ) -> None:
        dash = ' stroke-dasharray="4,3"' if dashed else ""
        m_attr = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"{dash}{m_attr}/>'
        )

    def path(
        self,
        d: str,
        color: str = "#334155",
        width: float = 1.6,
        dashed: bool = False,
        marker: Optional[str] = "arrow",
    ) -> None:
        dash = ' stroke-dasharray="4,3"' if dashed else ""
        m_attr = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round"{dash}{m_attr}/>'
        )

    def elbow(
        self,
        points: Sequence[Tuple[float, float]],
        radius: float = 8.0,
        color: str = "#334155",
        width: float = 1.6,
        dashed: bool = False,
        marker: Optional[str] = "arrow",
    ) -> None:
        if len(points) < 2:
            return
        if len(points) == 2:
            self.arrow(points[0][0], points[0][1], points[1][0], points[1][1], color=color, width=width, dashed=dashed, marker=marker)
            return

        cmds = [f"M {points[0][0]:.1f} {points[0][1]:.1f}"]
        for i in range(1, len(points) - 1):
            p0 = points[i - 1]
            p1 = points[i]
            p2 = points[i + 1]
            v1 = (p1[0] - p0[0], p1[1] - p0[1])
            v2 = (p2[0] - p1[0], p2[1] - p1[1])
            len1 = math.hypot(*v1)
            len2 = math.hypot(*v2)
            r = min(radius, len1 * 0.45, len2 * 0.45)
            if r < 0.5 or len1 < 1e-6 or len2 < 1e-6:
                cmds.append(f"L {p1[0]:.1f} {p1[1]:.1f}")
                continue
            sx = p1[0] - (v1[0] / len1) * r
            sy = p1[1] - (v1[1] / len1) * r
            ex = p1[0] + (v2[0] / len2) * r
            ey = p1[1] + (v2[1] / len2) * r
            cmds.append(f"L {sx:.1f} {sy:.1f} Q {p1[0]:.1f} {p1[1]:.1f} {ex:.1f} {ey:.1f}")
        cmds.append(f"L {points[-1][0]:.1f} {points[-1][1]:.1f}")
        self.path(" ".join(cmds), color=color, width=width, dashed=dashed, marker=marker)

    def pill_label(
        self,
        cx: float,
        cy: float,
        label: str,
        color: str = "#475569",
        bg: str = "#FFFFFF",
        stroke: str = "#E2E8F0",
    ) -> None:
        w = max(36, len(label) * 6.0 + 16)
        h = 19
        self.add(
            f'<rect x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w:.1f}" height="{h}" '
            f'rx="9.5" fill="{bg}" stroke="{stroke}" stroke-width="1.0"/>'
        )
        self.text(cx, cy, label, size=10.0, weight=600, color=color)

    def legend(
        self,
        items: Iterable[Tuple[str, str]],
        y: float,
        x: float = 32,
        gap: float = 32,
    ) -> None:
        lx = x
        for st, lbl in items:
            fill, stroke, _ = PALETTE[st]
            self.add(
                f'<rect x="{lx:.1f}" y="{y - 6:.1f}" width="12" height="12" '
                f'rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>'
            )
            self.text(lx + 18, y, lbl, size=10.5, weight=500, color="#64748B", anchor="start")
            text_w = sum(7.5 if ch.isupper() else (4.2 if ch in " .·/()-1ilI" else 5.9) for ch in lbl)
            lx += max(text_w, 52) + gap

    def render(self) -> str:
        markers = []
        for mid, col in ARROW_MARKERS.items():
            markers.append(
                f'    <marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
                f'      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{col}"/>\n'
                f'    </marker>'
            )
        defs = (
            '  <defs>\n'
            '    <filter id="softShadow" x="-8%" y="-8%" width="116%" height="122%">\n'
            '      <feDropShadow dx="0" dy="1.5" stdDeviation="2.0" flood-color="#0F172A" flood-opacity="0.06"/>\n'
            '    </filter>\n'
            + "\n".join(markers)
            + '\n  </defs>'
        )
        bg = (
            f'  <rect x="1" y="1" width="{self.width - 2}" height="{self.height - 2}" '
            f'rx="{self.bg_rx}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>'
        )
        body = "\n  ".join(self.elements)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}">\n'
            f'{defs}\n{bg}\n  {body}\n</svg>\n'
        )


def build_tir_inference_pipeline() -> str:
    """End-to-End Tool-Integrated Reasoning & Weighted Entropy Voting Pipeline."""
    W, H = 1160, 560
    c = SVGCanvas(W, H)

    c.header(
        "AIMO-3 — Tool-Integrated Reasoning & Weighted Entropy Voting",
        "GPT-OSS 120B (5.1B Active MoE) on Single H100 80GB  ·  8 Parallel TIR Workers  ·  Composite 1 / H_eff Aggregation",
    )

    # Column Titles (y=86, containers at y=106 -> 20px clearance)
    c.text(129, 86, "1. Serving & Time Budget", size=12.2, weight=700, color="#334155")
    c.text(444, 86, "2. Multi-Turn Tool-Integrated Reasoning", size=12.2, weight=700, color="#334155")
    c.text(806, 86, "3. Early Stop & Entropy", size=12.2, weight=700, color="#334155")
    c.text(1044, 86, "4. Weighted Vote", size=12.2, weight=700, color="#334155")

    # ==========================================================================
    # COL 1: SERVING & ADAPTIVE BUDGET (x = 32..226, w = 194)
    # ==========================================================================
    c.container(32, 106, 194, 178, title="Input & Budget", badge="17.4k s")
    c.box(46, 142, 166, 56, "LaTeX Problem", style="io", sublabel="Harmony High-Effort", font_size=11.8)
    c.arrow(129, 198, 129, 214)
    c.box(46, 218, 166, 52, "Adaptive Budget", style="highlight", sublabel="270s Base · 900s Cap", font_size=11.8)

    c.container(32, 300, 194, 186, title="Single H100 80GB", badge="vLLM")
    c.box(46, 336, 166, 60, "GPT-OSS 120B", style="ffn", sublabel="5.1B Active · QLoRA Merged", font_size=11.8)
    c.arrow(129, 396, 129, 412)
    c.box(46, 416, 166, 56, "vLLM Server", style="slate", sublabel="FP8 KV · Prefix · 65K Ctx", font_size=11.8)

    # ==========================================================================
    # COL 2: PARALLEL TIR EXECUTION LOOP (x = 264..624, w = 360, y = 106..486)
    # ==========================================================================
    c.container(
        264, 106, 360, 380,
        title="Parallel TIR Workers",
        badge="8 × ≤ 128 Turns",
        fill="#F8FAFC",
        stroke="#0D9488",
        title_color="#0F766E",
    )

    # Row 1: Stream Completion -> Harmony Router
    c.box(282, 152, 154, 60, "Stream Tokens", style="accent", sublabel="T=1.0 · min_p=0.02 · top-5", font_size=11.5)
    c.arrow(436, 182, 460, 182, color="#7C3AED", marker="arrowPurple")
    c.box(464, 152, 142, 60, "Harmony Parser", style="highlight", sublabel="python vs final channel", font_size=11.5)

    # Row 2: Persistent Jupyter Kernel Pool (closed multi-turn loop!)
    c.box(292, 282, 304, 64, "Persistent Jupyter Pool", style="attn", sublabel="16 Kernels · SymPy · NumPy · Auto-print()", font_size=11.8)

    # Downward tool call: Harmony Parser -> Jupyter Pool
    c.arrow(535, 212, 535, 279, color="#EA580C", marker="arrowOrange")
    c.pill_label(535, 246, "python call", color="#C2410C", bg="#FFF7ED", stroke="#FED7AA")

    # Upward tool return: Jupyter Pool -> Stream Tokens
    c.arrow(359, 282, 359, 215, color="#0D9488", marker="arrowTeal")
    c.pill_label(359, 246, "stdout → ctx", color="#0F766E", bg="#F0FDFA", stroke="#99F6E4")

    # Row 3: Attempt Output Telemetry (centered arrow + pill right on top!)
    c.box(282, 398, 324, 66, "Per-Attempt Trace Telemetry", style="slate", sublabel="Extracted \\boxed{} Int + Streamed Token Logprobs", font_size=11.5)
    c.arrow(444, 346, 444, 395, color="#475569", marker="arrow")
    c.pill_label(444, 370, "Reset kernel · emit trace", color="#475569", bg="#FFFFFF", stroke="#E2E8F0")

    # Clean Col 1 -> Col 2 connectors (separate vertical rails x=239 and x=249 -> ZERO overlap!)
    c.elbow([(212, 244), (239, 244), (239, 170), (279, 170)], radius=6.5, color="#334155", marker="arrow")
    c.elbow([(212, 444), (249, 444), (249, 194), (279, 194)], radius=6.5, color="#4F46E5", marker="arrow")

    # ==========================================================================
    # COL 3: EARLY STOP GATE + COMPOSITE ENTROPY (x = 686..926, w = 240)
    # ==========================================================================
    # Top container: Early-Stopping Gate (y=106..238)
    c.container(
        686, 106, 240, 132,
        title="Early-Stopping Gate",
        badge="4 / 8 Match",
        fill="#FFF7ED",
        stroke="#EA580C",
        title_color="#C2410C",
    )
    c.box(702, 146, 208, 70, "Consensus Monitor", style="highlight", sublabel="4 Identical Ints → Cancel Rest", font_size=11.6)

    # Col 2 -> Early Stop (final channel) & Cancel Feedback (wide 62px gutter x=624..686 -> ZERO border touch!)
    c.arrow(606, 194, 699, 194, color="#0D9488", marker="arrowTeal")
    c.pill_label(655, 213, "final", color="#0F766E", bg="#F0FDFA", stroke="#99F6E4")
    c.arrow(702, 164, 627, 164, color="#EA580C", dashed=True, marker="arrowOrange")
    c.pill_label(655, 145, "stop", color="#C2410C", bg="#FFF7ED", stroke="#FED7AA")

    # Bottom container: Composite Entropy Metric (y=258..486)
    c.container(
        686, 258, 240, 228,
        title="Composite Entropy",
        badge="H_eff",
        fill="#FAF5FF",
        stroke="#7C3AED",
        title_color="#6D28D9",
    )
    c.box(702, 294, 208, 56, "Token Shannon Entropy", style="accent", sublabel="H_t = −Σ p log₂ p  (top-5)", font_size=11.5)
    c.arrow(806, 350, 806, 370, color="#7C3AED", marker="arrowPurple")
    c.multiline_card(
        702, 374, 208, 94,
        title="5-Term Confidence Metric",
        lines=[
            "• 0.3·mean + 0.4·decay(0.995)",
            "• + 0.2·std + 0.9·high(>2.0b)",
            "• − 0.1·low_streak (<0.5b)",
        ],
        style="white",
    )

    # Col 2 Telemetry -> Col 3 Composite Entropy (clean horizontal elbow in 62px gutter!)
    c.elbow([(606, 431), (655, 431), (655, 322), (699, 322)], radius=7.0, color="#7C3AED", marker="arrowPurple")

    # ==========================================================================
    # COL 4: WEIGHTED ENTROPY VOTING & FINAL OUTPUT (x = 960..1128, w = 168)
    # ==========================================================================
    c.container(960, 106, 168, 380, title="Aggregation", badge="1 / H_eff")

    vx = 1044
    vw = 142
    vx0 = vx - vw / 2  # 973..1115

    c.box(vx0, 152, vw, 66, "Inverse Weight", style="accent", sublabel="w_i = 1 / H_eff(i)", font_size=11.5)
    c.arrow(vx, 218, vx, 256, color="#7C3AED", marker="arrowPurple")
    c.box(vx0, 260, vw, 66, "Vote Summation", style="attn", sublabel="Score(a) = Σ w_i", font_size=11.5)
    c.arrow(vx, 326, vx, 364, color="#0D9488", marker="arrowTeal")
    c.box(vx0, 368, vw, 72, "Final Answer", style="io", sublabel="argmax ∈ [0, 99999]", font_size=11.6)

    # Col 3 -> Col 4 connectors (clean elbows in gutter x=943, ZERO crossings!)
    c.arrow(910, 181, 970, 181, color="#334155", marker="arrow")
    c.elbow([(910, 421), (943, 421), (943, 198), (970, 198)], radius=7.0, color="#7C3AED", marker="arrowPurple")

    # Legend (y=524)
    c.legend(
        [
            ("io", "Problem / Final Answer"),
            ("ffn", "GPT-OSS 120B MoE"),
            ("attn", "Jupyter Pool / Voting"),
            ("highlight", "Budget / Parser / Early Stop"),
            ("accent", "Token Stream / Entropy"),
            ("slate", "vLLM / Telemetry"),
        ],
        y=524,
        x=32,
        gap=36,
    )

    return c.render()


def build_qlora_distillation_workflow() -> str:
    """Distillation, Harmony Formatting, 4-Bit Unsloth QLoRA & Streaming Shard Merge."""
    W, H = 1160, 460
    c = SVGCanvas(W, H)

    c.header(
        "AIMO-3 — Knowledge Distillation, Harmony QLoRA & Streaming Merge",
        "Code-Augmented Teacher Distillation  ·  4-Bit Unsloth QLoRA SFT  ·  Constant-RAM CPU Shard Merge to HuggingFace & Kaggle",
    )

    # Stage 1: Teacher Distillation (x = 32..276, w = 244)
    c.container(32, 96, 244, 294, title="1. Trace Distillation", badge="kbench")
    c.box(48, 136, 212, 60, "MATH Level-5 Set", style="io", sublabel="Integers ∈ [0, 99999]", font_size=11.8)
    c.arrow(154, 196, 154, 218)
    c.box(48, 222, 212, 62, "Teacher + Python", style="attn", sublabel="Gemini 2.5 · ≤ 6 Code Turns", font_size=11.8)
    c.arrow(154, 284, 154, 306, color="#0D9488", marker="arrowTeal")
    c.box(48, 310, 212, 60, "distill_traces.json", style="slate", sublabel="~350 Verified JSON Traces", font_size=11.8)

    # Stage 2: Filter & Harmony Format (x = 312..566, w = 254)
    c.container(312, 96, 254, 294, title="2. Filter & Format", badge="Harmony")
    c.box(328, 136, 222, 60, "Quality Filtering", style="highlight", sublabel="Correct Only · 1–20 Tool Calls", font_size=11.8)
    c.arrow(439, 196, 439, 218)
    c.box(328, 222, 222, 62, "Code Verification", style="attn", sublabel="Subprocess Exec · 60s Cap", font_size=11.8)
    c.arrow(439, 284, 439, 306, color="#0D9488", marker="arrowTeal")
    c.box(328, 310, 222, 60, "Harmony Schema", style="slate", sublabel="analysis · python · final", font_size=11.8)

    # Stage 3: Unsloth QLoRA SFT (x = 602..856, w = 254, Highlighted Lavender)
    c.container(
        602, 96, 254, 294,
        title="3. QLoRA Fine-Tuning",
        badge="H100 ~65GB",
        fill="#FAF5FF",
        stroke="#7C3AED",
        title_color="#6D28D9",
    )
    c.box(618, 136, 222, 60, "4-Bit GPT-OSS 120B", style="ffn", sublabel="Unsloth BnB · Max Len 8192", font_size=11.8)
    c.arrow(729, 196, 729, 218, color="#7C3AED", marker="arrowPurple")
    c.box(618, 222, 222, 62, "Unsloth QLoRA SFT", style="accent", sublabel="r=16 · α=16 · qkvo + MLP", font_size=11.8)
    c.arrow(729, 284, 729, 306, color="#7C3AED", marker="arrowPurple")
    c.box(618, 310, 222, 60, "LoRA Adapter", style="accent", sublabel="~500 MB Safetensors", font_size=11.8)

    # Stage 4: Streaming CPU Shard Merge (x = 892..1128, w = 236)
    c.container(892, 96, 236, 294, title="4. Streaming Merge", badge="CPU 5–10GB")
    c.box(908, 136, 204, 62, "Shard-by-Shard", style="highlight", sublabel="W + (α/r)·B@A (1 Shard/RAM)", font_size=11.6)
    c.arrow(1010, 198, 1010, 220, color="#EA580C", marker="arrowOrange")
    c.box(908, 224, 204, 60, "Stream → HF Hub", style="slate", sublabel="Bypass 240GB Disk Limit", font_size=11.8)
    c.arrow(1010, 284, 1010, 306)
    c.box(908, 310, 204, 60, "Merged Kaggle Model", style="io", sublabel="Served via vLLM FP8 KV", font_size=11.6)

    # Inter-stage orthogonal connectors (ZERO crossings!)
    c.elbow([(260, 340), (294, 340), (294, 166), (325, 166)], radius=7.5, color="#334155", marker="arrow")
    c.elbow([(550, 340), (584, 340), (584, 253), (615, 253)], radius=7.5, color="#7C3AED", marker="arrowPurple")
    c.elbow([(840, 340), (874, 340), (874, 167), (905, 167)], radius=7.5, color="#EA580C", marker="arrowOrange")

    # Legend (y=424)
    c.legend(
        [
            ("io", "Source / Deployed Model"),
            ("attn", "Python Execution & Verification"),
            ("highlight", "Filtering / Streaming Merge"),
            ("ffn", "4-Bit Base Backbone"),
            ("accent", "QLoRA Fine-Tuning"),
            ("slate", "JSON / Hub Artifacts"),
        ],
        y=424,
        x=32,
        gap=36,
    )

    return c.render()


def main() -> None:
    out_dir = pathlib.Path(__file__).resolve().parent / "diagrams"
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = out_dir / "tir_inference_pipeline.svg"
    p1.write_text(build_tir_inference_pipeline(), encoding="utf-8")
    print(f"Wrote {p1}")

    p2 = out_dir / "qlora_distillation_workflow.svg"
    p2.write_text(build_qlora_distillation_workflow(), encoding="utf-8")
    print(f"Wrote {p2}")


if __name__ == "__main__":
    main()
