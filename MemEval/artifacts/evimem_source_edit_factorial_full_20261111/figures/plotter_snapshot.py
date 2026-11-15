#!/usr/bin/env python3
"""Render source/edit factorial summaries without opening the source campaign.

Example (use an environment with matplotlib):
    python scripts/plot_evimem_source_edit_factorial.py artifacts/STUDY/summary.json

Reads only the supplied, completed summary. Writes a seven-contrast forest plot,
a four-cell quality/cost table, data bindings and vector/raster renderings to an
artifact directory. It never recomputes statistics or reads model outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

STUDY = "source_edit_factorial_v1"
CELLS = ("SOURCE_PATCH", "NO_SOURCE_PATCH", "SOURCE_REWRITE", "NO_SOURCE_REWRITE")
METRICS = ("f1", "judge_mean")
CONTRASTS = (
    ("source_given_patch", "Source requirement with local patch"),
    ("source_given_rewrite", "Source requirement with full rewrite"),
    ("locality_given_source", "Local-edit policy with source requirement"),
    ("locality_without_source", "Local-edit policy without requirement"),
    ("source_marginal", "Source requirement: marginal effect"),
    ("locality_marginal", "Local-edit policy: marginal effect"),
    ("interaction", "Source-by-local-edit interaction"),
)
COEFFICIENTS = (
    (1, -1, 0, 0), (0, 0, 1, -1), (1, 0, -1, 0), (0, 1, 0, -1),
    (0.5, -0.5, 0.5, -0.5), (0.5, 0.5, -0.5, -0.5), (1, -1, -1, 1),
)
TEXT = "#26323D"
MUTED = "#596670"
F1_COLOR, JUDGE_COLOR = "#245E87", "#177D75"


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Missing or non-finite {name}")
    return float(value)


def pipeline_cost_selection(summary):
    arms = summary["costs"]["arms"]
    exposed = [arms[cell].get("attempt_inclusive_pipeline", {}) for cell in CELLS
               if arms[cell].get("attempt_inclusive_pipeline", {}).get(
                   "unrecorded_attempt_exposure", False
               )]
    if exposed:
        bounds = [cost.get("unrecorded_call_bound") for cost in exposed]
        bound = bounds[0]
        if (not isinstance(bound, list) or len(bound) != 2
                or any(type(value) is not int or value < 0 for value in bound)
                or bound[0] > bound[1] or any(item != bound for item in bounds)):
            raise ValueError("Missing or inconsistent shared interruption call bound")
        return {
            "basis": "fixed_common_upstream_pipeline",
            "reason": "Use logical costs for every cell because an interruption left "
                      "possible unrecorded physical requests.",
            "unrecorded_attempt_exposure": True,
            "unrecorded_call_bound": bound,
            "exposure_scope": "Shared across the campaign; not additive across cells.",
            "physical_bill_status": "unknown",
        }
    available = ["attempt_inclusive_pipeline" in summary["costs"]["arms"][cell]
                 for cell in CELLS]
    if any(available) and not all(available):
        raise ValueError("Cannot mix attempt-inclusive and logical costs across cells")
    attempts = all(available)
    return {
        "basis": "attempt_inclusive_pipeline" if attempts else "fixed_common_upstream_pipeline",
        "reason": "All cells provide attempt-inclusive costs." if attempts else
                  "This summary provides only logical pipeline costs.",
        "unrecorded_attempt_exposure": False,
        "unrecorded_call_bound": [0, 0],
        "exposure_scope": None,
        "physical_bill_status": "recorded_attempts" if attempts else "not_provided",
    }


def pipeline_cost_key(summary):
    return pipeline_cost_selection(summary)["basis"]


def validate(summary):
    if summary.get("status") != "complete" or summary.get("study") != STUDY:
        raise ValueError("A completed source_edit_factorial_v1 summary is required")
    if summary.get("kind") not in {"smoke", "full"}:
        raise ValueError("Unknown experiment kind")
    for key in ("questions", "source_groups"):
        if type(summary.get(key)) is not int or summary[key] < 1:
            raise ValueError(f"Invalid {key}")
    boot = summary["bootstrap"]
    if boot["confidence"] != 0.95 or boot["unit"] != "paired whole conversation":
        raise ValueError("Unexpected confidence interval definition")
    if set(summary["factorial_effects"]) != {key for key, _ in CONTRASTS}:
        raise ValueError("Expected all seven registered contrasts")
    for (key, _), weights in zip(CONTRASTS, COEFFICIENTS, strict=True):
        effect = summary["factorial_effects"][key]
        expected = {cell: weight for cell, weight in zip(CELLS, weights) if weight}
        if effect["coefficients"] != expected:
            raise ValueError(f"Unexpected coefficients: {key}")
        if (effect["n_cases"], effect["n_groups"]) != (
            summary["questions"], summary["source_groups"]
        ):
            raise ValueError(f"Contrast population mismatch: {key}")
        for metric in METRICS:
            row = effect["metrics"][metric]
            point = finite(row["delta_pp"], key)
            lo, hi = [finite(value, key) for value in row["ci95_pp"]]
            if lo > hi:
                raise ValueError(f"Reversed interval: {key}")
            recomputed = math.fsum(
                weight * finite(summary["arm_scores_percent"][cell][metric], cell)
                for cell, weight in expected.items()
            )
            if not math.isclose(point, recomputed, abs_tol=1e-7):
                raise ValueError(f"Contrast and cell score disagree: {key}/{metric}")
    for cell in CELLS:
        for metric in METRICS:
            if not 0 <= finite(summary["arm_scores_percent"][cell][metric], cell) <= 100:
                raise ValueError(f"Score is outside 0-100: {cell}")
        cost = summary["costs"]["arms"][cell][pipeline_cost_key(summary)]
        if type(cost["calls"]) is not int or cost["calls"] < 0:
            raise ValueError(f"Invalid pipeline call count: {cell}")
        if cost["usage_complete"]:
            for field in ("input_tokens", "output_tokens", "reasoning_tokens"):
                if type(cost[field]) is not int or cost[field] < 0:
                    raise ValueError(f"Invalid complete token usage: {cell}/{field}")
            if cost["reasoning_tokens"] > cost["output_tokens"]:
                raise ValueError(f"Reasoning tokens exceed output tokens: {cell}")


def subtitle(summary):
    sample = (
        f"LoCoMo development | {summary['questions']:,} questions | "
        f"{summary['source_groups']} conversations"
    )
    if summary["kind"] == "smoke":
        return sample + " | SMOKE: interface validation only"
    return sample + " | One generated output set"


def signed(value):
    # Preserve the direction of small CI endpoints instead of rounding them to zero.
    if abs(value) < 1e-12:
        return "0.00"
    return f"{value:+.3g}" if abs(value) < 0.005 else f"{value:+.2f}"


def interval_text(item):
    lo, hi = item["ci95_pp"]
    return f"{signed(item['delta_pp'])} [{signed(lo)}, {signed(hi)}]"


def save_figure(fig, output, stem, title):
    fig.savefig(output / f"{stem}.svg", metadata={"Title": title})
    fig.savefig(output / f"{stem}.pdf", metadata={"Title": title, "Author": ""})
    fig.savefig(output / f"{stem}.png", dpi=180)


def forest_plot(summary, output, plt):
    from matplotlib.ticker import MaxNLocator

    fig = plt.figure(figsize=(14.2, 6.8), facecolor="white")
    grid = fig.add_gridspec(
        1, 5, left=0.035, right=0.985, top=0.77, bottom=0.26,
        width_ratios=(3.6, 2.2, 2.0, 2.2, 2.0), wspace=0.08,
    )
    label_ax = fig.add_subplot(grid[0, 0])
    metric_axes = [fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 3])]
    value_axes = [fig.add_subplot(grid[0, 2]), fig.add_subplot(grid[0, 4])]
    axes = [label_ax, *metric_axes, *value_axes]
    for ax in axes:
        ax.set_ylim(6.55, -0.55)
        ax.set_yticks([])
        for border in ax.spines.values():
            border.set_visible(False)
    for ax in [label_ax, *value_axes]:
        ax.set_xlim(0, 1)
        ax.set_xticks([])
    all_values = [
        value
        for key, _ in CONTRASTS
        for metric in METRICS
        for value in (
            summary["factorial_effects"][key]["metrics"][metric]["delta_pp"],
            *summary["factorial_effects"][key]["metrics"][metric]["ci95_pp"],
        )
    ]
    bound = max(1.0, max(abs(value) for value in all_values) * 1.16)
    for metric, ax, value_ax, color, marker, name in zip(
        METRICS, metric_axes, value_axes, (F1_COLOR, JUDGE_COLOR),
        ("o", "s"), ("F1", "Judge mean"), strict=True,
    ):
        ax.set_xlim(-bound, bound)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.grid(axis="x", color="#E7EBEE", linewidth=0.7, zorder=0)
        ax.axvline(0, color="#7C8992", linewidth=1, linestyle=(0, (3, 3)), zorder=1)
        ax.tick_params(axis="x", length=0, labelsize=9, pad=7)
        ax.set_xlabel("Difference (percentage points)", fontsize=9, labelpad=9)
        ax.set_title(name, loc="left", fontsize=12, color=color, pad=20, weight="bold")
        value_ax.set_title("Estimate [95% CI]", loc="left", fontsize=9.5, pad=20)
        for y, (key, _) in enumerate(CONTRASTS):
            item = summary["factorial_effects"][key]["metrics"][metric]
            point, (lo, hi) = item["delta_pp"], item["ci95_pp"]
            ax.hlines(y, lo, hi, color=color, linewidth=1.7, zorder=3)
            ax.vlines([lo, hi], y - 0.075, y + 0.075, color=color, linewidth=1, zorder=3)
            ax.plot(point, y, marker=marker, color=color, markersize=5, zorder=4)
            value_ax.text(0, y, interval_text(item), va="center", fontsize=9.3)
    label_ax.set_title("Predeclared contrast", loc="left", fontsize=10, pad=20, weight="bold")
    for y, (_, label) in enumerate(CONTRASTS):
        label_ax.text(0, y, label, va="center", fontsize=10)
    for ax in axes:
        ax.axhline(3.5, color="#D7DDE1", linewidth=0.8)
        ax.axhline(5.5, color="#D7DDE1", linewidth=0.8)
    fig.text(0.035, 0.945, "Source requirements and local editing", fontsize=17, weight="bold")
    fig.text(0.035, 0.900, subtitle(summary), fontsize=10.5, color=MUTED)
    fig.text(
        0.035, 0.855,
        "Source effect: required - optional. Local-edit effect: patch - rewrite. "
        "Interaction: source effect with patch - with rewrite.",
        fontsize=9.5, color=MUTED,
    )
    draws = summary["bootstrap"]["draws"]
    notes = [
        f"95% CIs: {draws:,} paired whole-conversation bootstrap draws; "
        "exploratory and unadjusted; "
        "conditional on this generated output set.",
        "F1 averages conversation means equally. "
        "Judge averages accuracy, relevance and completeness "
        "over questions. Both panels use the same scale.",
        "The source factor changes EDIT coordinate requirements, with evidence and AR retained. "
        "The local-edit factor changes the full patch-policy bundle.",
        f"Study: {STUDY}. All seven registered contrasts are shown; "
        "no contrast is filtered by its sign or interval.",
    ]
    for y, note in zip((0.155, 0.117, 0.079, 0.041), notes, strict=True):
        fig.text(0.035, y, note, fontsize=9, color=MUTED)
    save_figure(fig, output, "factorial_contrasts", "Source/edit factorial: all seven contrasts")
    plt.close(fig)


def cell_rows(summary):
    rows = []
    cost_key = pipeline_cost_key(summary)
    for cell in CELLS:
        cost = summary["costs"]["arms"][cell][cost_key]
        source = not cell.startswith("NO_SOURCE")
        local = cell.endswith("PATCH")
        rows.append({
            "arm": cell,
            "source_requirement": "Required" if source else "Optional",
            "edit_policy": "Local patch" if local else "Full rewrite",
            "f1_percent": summary["arm_scores_percent"][cell]["f1"],
            "judge_mean_percent": summary["arm_scores_percent"][cell]["judge_mean"],
            "pipeline_calls": cost["calls"],
            "pipeline_input_tokens": cost["input_tokens"],
            "pipeline_output_tokens": cost["output_tokens"],
            "pipeline_input_plus_output_tokens": (
                cost["input_tokens"] + cost["output_tokens"] if cost["usage_complete"] else None
            ),
            "usage_complete": cost["usage_complete"],
            "pipeline_cost_basis": cost_key,
        })
    return rows


def cell_table(summary, output, plt):
    selection = pipeline_cost_selection(summary)
    attempts = selection["basis"] == "attempt_inclusive_pipeline"
    exposed = selection["unrecorded_attempt_exposure"]
    fig = plt.figure(figsize=(12.0, 4.8), facecolor="white")
    ax = fig.add_axes((0.035, 0.345, 0.93, 0.355))
    ax.set_axis_off()
    headers = ["EDIT source\ncoordinates", "EDIT policy", "F1 (%)", "Judge (%)",
               "Pipeline calls\nincluding retries" if attempts else "Logical\npipeline calls",
               "Pipeline input +\noutput tokens" if attempts else "Logical input +\noutput tokens"]
    values = []
    for row in cell_rows(summary):
        total = row["pipeline_input_plus_output_tokens"]
        values.append([
            row["source_requirement"], row["edit_policy"], f"{row['f1_percent']:.2f}",
            f"{row['judge_mean_percent']:.2f}", f"{row['pipeline_calls']:,}",
            "Unknown" if total is None else f"{total:,}",
        ])
    table = ax.table(
        cellText=values, colLabels=headers, cellLoc="center", loc="center",
        colWidths=[0.18, 0.20, 0.12, 0.12, 0.15, 0.23], bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#DBE1E5")
        cell.set_linewidth(0.55)
        cell.set_text_props(color=TEXT)
        cell.PAD = 0.07
        if row == 0:
            cell.set_facecolor("#EAF0F4")
            cell.set_text_props(weight="bold", fontsize=10.5)
        else:
            cell.set_facecolor("#F7F9FA" if row % 2 == 0 else "white")
    title = "Four factorial cells: quality and " + (
        "full pipeline cost" if attempts else "logical pipeline cost"
    )
    fig.text(0.035, 0.925, title,
             fontsize=16, weight="bold")
    fig.text(0.035, 0.864, subtitle(summary), fontsize=10.5, color=MUTED)
    fig.text(
        0.035, 0.782,
        "All four cells share newly generated SC/PG, AR and the same routing gate "
        "in this experiment.",
        fontsize=10, color=MUTED,
    )
    allocation = (
        "Pipeline totals include all physical upstream + the cell's AR/EDIT attempts, "
        "including operational retries and schema-invalid responses."
        if attempts else
        "Logical pipeline totals count successful upstream + AR/EDIT stages once; "
        "operational retries are excluded."
    )
    notes = [
        allocation,
        "Input + output tokens are unweighted counts; "
        "reasoning tokens are already included in output. "
        "Unknown totals are shown as Unknown.",
        "Each cell excludes Judge and the other cells' EDIT work. "
        "These are standalone pipeline allocations, not the full four-cell experiment invoice.",
        "Required: EDIT source coordinates are requested and validated. "
        "Optional: that requirement is removed. "
        "Both retain source evidence and AR.",
        "F1 uses equal conversation means; Judge uses the question mean of three dimensions. "
        "Scores are conditional on one generated output set.",
        f"Study: {STUDY}. Development data; no earlier experiment rows are included.",
    ]
    if exposed:
        lower, upper = selection["unrecorded_call_bound"]
        notes.insert(
            1, f"Physical bill is unknown after SIGTERM: {lower}-{upper} possible "
            "unrecorded Reader calls, shared across the campaign (not additive across cells).",
        )
    note_positions = ([0.285 - 0.038 * index for index in range(7)] if exposed else
                      (0.268, 0.224, 0.180, 0.136, 0.092, 0.048))
    for y, note in zip(note_positions, notes, strict=True):
        fig.text(0.035, y, note, fontsize=8.7, color=MUTED)
    save_figure(fig, output, "factorial_quality_cost",
                "Source/edit factorial: four-cell quality and cost")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    source = args.summary.resolve()
    payload = source.read_bytes()
    summary = json.loads(payload)
    validate(summary)
    output = (args.output_dir or source.parent / "figures").resolve()
    campaign = Path(summary["campaign"]).resolve()
    if output == campaign or campaign in output.parents:
        raise ValueError("Plots must be outside the frozen campaign")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": False, "savefig.facecolor": "white",
    })
    output.mkdir(parents=True, exist_ok=True)
    forest_plot(summary, output, plt)
    cell_table(summary, output, plt)
    plot_data = {
        "study": STUDY, "kind": summary["kind"], "scope": summary["scope"],
        "questions": summary["questions"], "source_groups": summary["source_groups"],
        "source_summary": str(source), "source_summary_sha256": digest(payload),
        "protocol_sha256": summary["protocol_sha256"], "design_sha256": summary["design_sha256"],
        "bootstrap": summary["bootstrap"],
        "contrasts": {key: summary["factorial_effects"][key] for key, _ in CONTRASTS},
        "quality_cost_rows": cell_rows(summary),
        "cost_selection": pipeline_cost_selection(summary),
        "cost_scope": summary["costs"]["scope"],
    }
    (output / "plot_data.json").write_text(json.dumps(plot_data, indent=2) + "\n")
    script_bytes = Path(__file__).read_bytes()
    (output / "plotter_snapshot.py").write_bytes(script_bytes)
    if source.read_bytes() != payload:
        raise RuntimeError("Summary changed during rendering; rerun after it stabilizes")
    names = [f"{stem}.{suffix}" for stem in ("factorial_contrasts", "factorial_quality_cost")
             for suffix in ("svg", "pdf", "png")]
    names += ["plot_data.json", "plotter_snapshot.py"]
    manifest = {
        "status": "rendered", "created_at": datetime.now(timezone.utc).isoformat(),
        "summary_sha256": digest(payload), "plotter_sha256": digest(script_bytes),
        "matplotlib_version": matplotlib.__version__,
        "files": {name: digest((output / name).read_bytes()) for name in names},
    }
    (output / "render_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": "rendered", "study": STUDY, "kind": summary["kind"],
                      "contrasts": len(CONTRASTS), "cells": len(CELLS), "directory": str(output)}))


if __name__ == "__main__":
    main()
