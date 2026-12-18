#!/usr/bin/env python3
"""Generate deterministic PNG and SVG benchmark figures directly from companion/results/*.json."""

import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def load_json(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#cbd5e1",
        "figure.facecolor": "white",
        "axes.facecolor": "#fcfcfd",
        "svg.hashsalt": "grouped-split-kv-2026",
    })


def save_deterministic(fig, stem: str):
    png_path = FIGURES / f"{stem}.png"
    svg_path = FIGURES / f"{stem}.svg"
    fig.savefig(png_path, bbox_inches="tight", metadata={"Software": "matplotlib"})
    fig.savefig(svg_path, bbox_inches="tight", metadata={"Date": None, "Creator": "matplotlib"})
    # Enforce LF line endings on SVG so git blob hashes match working tree on all platforms
    svg_bytes = svg_path.read_bytes().replace(b"\r\n", b"\n")
    svg_path.write_bytes(svg_bytes)


def plot_speedup_vs_batch_size(d4564, d9655):
    tests = ["tg64", "pp2", "pp3", "pp5", "pp9", "pp17", "pp33", "pp63"]
    labels = ["1\n(tg64)", "2", "3", "5", "9", "17", "33", "63"]
    x = np.arange(len(tests))

    def get_series(data, model_key, ratio_key):
        idx = {(e["model_key"], e["test"]): e for e in data["summary"]["suite_a_intervals"]}
        return [float(idx[(model_key, t)][ratio_key]["mean_ratio"]) for t in tests]

    # Compute clean R1-R2 value for 9655P Llama pp63 dynamically for footnote
    idx9655 = {(e["model_key"], e["test"]): e for e in d9655["summary"]["suite_a_intervals"]}
    e_l63 = idx9655[("llama31_8b", "pp63")]
    r12_l63 = float(np.mean(e_l63["arms"]["grouped_v2_auto"]["vals"][:2]) / np.mean(e_l63["arms"]["stock_auto"]["vals"][:2]))
    e_ltg = idx9655[("llama31_8b", "tg64")]
    r12_ltg = float(np.mean(e_ltg["arms"]["grouped_v2_auto"]["vals"][:2]) / np.mean(e_ltg["arms"]["stock_auto"]["vals"][:2]))

    curves = [
        ("EPYC 9655P (12-ch) · Qwen2.5-7B (G=7)", d9655, "qwen25_7b", "#2563eb", "o"),
        ("EPYC 9655P (12-ch) · Llama-3.1-8B (G=4, 3-launch mean)", d9655, "llama31_8b", "#0891b2", "s"),
        ("EPYC 4564P (2-ch) · Qwen2.5-7B (G=7)", d4564, "qwen25_7b", "#d97706", "^"),
        ("EPYC 4564P (2-ch) · Llama-3.1-8B (G=4)", d4564, "llama31_8b", "#dc2626", "D"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), dpi=180)
    y1_all = {}
    for label, data, mkey, color, marker in curves:
        y1 = get_series(data, mkey, "portable_vs_stock_auto")
        y2 = get_series(data, mkey, "portable_vs_fa_off")
        y1_all[(data is d9655, mkey)] = y1
        ax1.plot(x, y1, color=color, marker=marker, linewidth=2.2, markersize=6, label=label)
        ax2.plot(x, y2, color=color, marker=marker, linewidth=2.2, markersize=6, label=label)

    tg_min = min(v[0] for v in y1_all.values())
    tg_max = max(v[0] for v in y1_all.values())
    q96_63 = y1_all[(True, "qwen25_7b")][-1]
    l45_63 = y1_all[(False, "llama31_8b")][-1]

    # Panel 1: vs default -fa auto
    ax1.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.1)
    ax1.set_title("Speedup vs. Default (-fa auto) at 32K (3-Launch Mean)")
    ax1.set_xlabel("Batch Size N (tokens evaluated together)")
    ax1.set_ylabel("Throughput Speedup (x, higher is better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 17.8)
    ax1.grid(True, axis="y")
    ax1.annotate(f"{q96_63:.2f}x", xy=(7, q96_63), xytext=(6.08, 16.55), fontsize=9, fontweight="bold", color="#2563eb")
    ax1.annotate(f"{l45_63:.2f}x", xy=(7, l45_63), xytext=(6.08, 11.95), fontsize=9, fontweight="bold", color="#dc2626")
    ax1.annotate(f"{tg_min:.2f}x–{tg_max:.2f}x\n(plain decode)", xy=(0, tg_max), xytext=(0.18, 9.5),
                 arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1),
                 fontsize=8.8, color="#1e293b", bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1"))

    # Panel 2: vs -fa off (-fa 0)
    ax2.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.1)
    ax2.set_title("Speedup vs. -fa 0 at 32K (3-Launch Mean)")
    ax2.set_xlabel("Batch Size N (tokens evaluated together)")
    ax2.set_ylabel("Throughput Speedup vs. -fa 0 (x)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0.85, 2.65)
    ax2.grid(True, axis="y")
    ax2.text(
        0.04, 0.94,
        "Grouped Split-KV (-fa auto) beats -fa 0 across all 32 cells\n"
        "while avoiding -fa 0 overhead:\n"
        "  • +1.70 to +1.99 GiB extra peak RSS\n"
        "  • 20.6%–35.9% lower pp512 prefill throughput",
        transform=ax2.transAxes, va="top", ha="left", fontsize=8.4, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.4", fc="#f1f5f9", ec="#94a3b8", lw=0.8),
    )

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.015), fontsize=9.0)
    fig.suptitle(
        f"Grouped Split-KV (Single-TU v2 on 7bc9394): Speedup vs. Batch Size (32K, t=8, Q4_K_M, F16 KV)\n"
        f"Note: 9655P Llama R1–R2 (excl. noisy stock launch 3) = {r12_ltg:.2f}x tg64 / {r12_l63:.2f}x pp63",
        fontsize=11.0, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0.11, 1, 0.91])
    save_deterministic(fig, "speedup_vs_batch_size")
    plt.close(fig)


def plot_speedup_vs_context_length(d4564, d9655):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), dpi=180)

    # Panel 1: Non-GQA MHA (Qwen1.5-1.8B-Chat, G=1) across depths d = 0, 2K, 8K, 32K
    depths = [0, 2048, 8192, 32768]
    dlabels = ["0", "2K", "8K", "32K"]
    x1 = np.arange(len(depths))

    def get_mha(data, test):
        idx = {(e["depth"], e["test"]): e["ratio"] for e in data["summary"]["suite_b_mha"]}
        return [float(idx[(d, test)]) for d in depths]

    m45_pp5 = get_mha(d4564, "pp5")
    m96_pp5 = get_mha(d9655, "pp5")
    ax1.plot(x1, m45_pp5, color="#dc2626", marker="o", lw=2.2, label="4564P · pp5 (G=1 MHA)")
    ax1.plot(x1, m96_pp5, color="#2563eb", marker="s", lw=2.2, label="9655P · pp5 (G=1 MHA)")
    ax1.plot(x1, get_mha(d4564, "pp3"), color="#f97316", marker="^", lw=1.8, linestyle="--", label="4564P · pp3 (G=1 MHA)")
    ax1.plot(x1, get_mha(d9655, "pp3"), color="#0891b2", marker="v", lw=1.8, linestyle="--", label="9655P · pp3 (G=1 MHA)")
    ax1.plot(x1, get_mha(d4564, "tg64"), color="#64748b", marker="d", lw=1.4, linestyle=":", label="4564P · tg64 (one_chunk)")
    ax1.plot(x1, get_mha(d9655, "tg64"), color="#475569", marker="x", lw=1.4, linestyle="-.", label="9655P · tg64 (one_chunk)")
    ax1.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax1.set_title("Context Scaling on Non-GQA MHA (Qwen1.5-1.8B, G=1, t=8)")
    ax1.set_xlabel("Context Depth d (KV cache tokens)")
    ax1.set_ylabel("Speedup vs. Stock -fa auto (x)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(dlabels)
    ax1.set_ylim(0.7, 5.1)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.annotate(f"{m45_pp5[-1]:.2f}x", xy=(3, m45_pp5[-1]), xytext=(2.52, 4.66), fontsize=9, fontweight="bold", color="#dc2626")
    ax1.annotate(f"{m96_pp5[-1]:.2f}x", xy=(3, m96_pp5[-1]), xytext=(2.66, 3.12), fontsize=9, fontweight="bold", color="#2563eb")

    # Panel 2: GQA Llama-3.1-8B (G=4) all 6 small-batch series (36 batch cells; 4 tg64 cells 1.02x-1.07x)
    ctests = ["pp2", "pp3", "pp9", "pp17", "pp33", "pp63"]
    x2 = np.arange(len(ctests))

    def get_c(data, depth, threads):
        idx = {(e["depth"], e["threads"], e["test"]): e["ratio"] for e in data["summary"]["suite_c_batches"]}
        return [float(idx[(depth, threads, t)]) for t in ctests]

    c96_32_16 = get_c(d9655, 32768, 16)
    c45_32_16 = get_c(d4564, 32768, 16)
    all_c_wins = sum(1 for d in (d4564, d9655) for e in d["summary"]["suite_c_batches"] if e["ratio"] > 1.0)
    all_c_tot = sum(len(d["summary"]["suite_c_batches"]) for d in (d4564, d9655))

    ax2.plot(x2, c96_32_16, color="#2563eb", marker="s", lw=2.2, label="9655P · 32K, t=16 (SMT)")
    ax2.plot(x2, c45_32_16, color="#dc2626", marker="o", lw=2.2, label="4564P · 32K, t=16 (SMT)")
    ax2.plot(x2, get_c(d9655, 2048, 8), color="#0891b2", marker="^", lw=1.7, linestyle="--", label="9655P · 2K, t=8")
    ax2.plot(x2, get_c(d4564, 2048, 8), color="#d97706", marker="v", lw=1.7, linestyle="--", label="4564P · 2K, t=8")
    ax2.plot(x2, get_c(d9655, 2048, 16), color="#6366f1", marker="d", lw=1.4, linestyle=":", label="9655P · 2K, t=16")
    ax2.plot(x2, get_c(d4564, 2048, 16), color="#16a34a", marker="P", lw=1.4, linestyle="-.", label="4564P · 2K, t=16")
    ax2.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax2.set_title(f"Llama-3.1-8B Batch Sweep: All 36 Small-Batch Cells ({all_c_wins}/{all_c_tot} incl. 4 tg64)")
    ax2.set_xlabel("Batch Size (llama-bench prompt tokens)")
    ax2.set_ylabel("Speedup vs. Stock -fa auto (x)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ctests)
    ax2.set_ylim(0.5, 14.3)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=8.0)
    ax2.annotate(f"{c96_32_16[-1]:.2f}x", xy=(5, c96_32_16[-1]), xytext=(4.22, 13.3), fontsize=9, fontweight="bold", color="#2563eb")
    ax2.annotate(f"{c45_32_16[-1]:.2f}x", xy=(5, c45_32_16[-1]), xytext=(4.22, 11.05), fontsize=9, fontweight="bold", color="#dc2626")

    fig.suptitle(
        "Grouped Split-KV (Single-TU v2 on 7bc9394, Single Launch): Non-GQA MHA (0–32K) and GQA (2K vs. 32K, t=8 & t=16)",
        fontsize=11.0, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.94])
    save_deterministic(fig, "speedup_vs_context_length")
    plt.close(fig)


def main():
    setup_style()
    d4564 = load_json("epyc_4564p_3launch_matrix.json")
    d9655 = load_json("epyc_9655p_3launch_matrix.json")
    plot_speedup_vs_batch_size(d4564, d9655)
    plot_speedup_vs_context_length(d4564, d9655)
    print("Generated deterministic figures (LF SVGs):")
    for p in sorted(FIGURES.glob("*")):
        b = p.read_bytes()
        crlf = b.count(b"\r\n") if p.suffix == ".svg" else 0
        print(f"  {p.name} ({len(b)} bytes, crlf={crlf})")


if __name__ == "__main__":
    main()
