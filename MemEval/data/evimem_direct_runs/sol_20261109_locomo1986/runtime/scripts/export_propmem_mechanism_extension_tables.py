#!/usr/bin/env python3
"""Export three editable LaTeX tables from a complete, hash-verified analysis.

An explicit --output-dir is required. This command never edits the manuscript,
runs models, computes new scores, or exports a partial experiment as a result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANALYSIS = ROOT / "data/mechanism_extension_20260916/final_analysis"
FONT_PT = 9
WIDTH_IN = 5.5
METRICS = (
    "memeval_f1_macro",
    "judge_mean",
    "nemori_f1_cat1_4",
    "nemori_bleu1_cat1_4",
)
STAGE_GROUPS = (
    (
        "Cumulative frozen stages",
        (
            ("A3", "A3: initial answer"),
            ("A16", "A16: + list repair"),
            ("A18", "A18: + scope check"),
            ("A19", "A19: + premise guard"),
            ("P1", "P1: + independent review"),
        ),
    ),
    ("Parallel path from A19", (("P2", "P2: restore-only"),)),
    (
        "Component deletion with downstream replay",
        (
            ("a3_a19_p1", r"A3 $\to$ A19 $\to$ P1"),
            ("a16_a19_p1", r"A16 $\to$ A19 $\to$ P1"),
            ("a18_plus_p1", "Without A19: A18 + P1"),
        ),
    ),
)
MECHANISM_GROUPS = (
    ("Frozen reference", (("P1", "Full P1 (frozen)"),)),
    (
        "Evidence available to proposal and verification",
        (
            ("p1_retrieved_only", "Retrieved sessions only"),
            ("p1_full_only", "Full history only"),
            ("focus_proposer_only", "Focus to proposer only"),
            ("focus_verifier_only", "Focus to verifier only"),
            ("random_focus", "Random focus + full history"),
            ("focus_only", "Focused excerpts only"),
        ),
    ),
    (
        "Verification policy",
        (
            ("p1_frozen_proposals_no_verifier", r"No independent verifier\textsuperscript{a}"),
            ("verifier_with_rationale", "Verifier sees proposal reason"),
            ("no_focus_no_verifier", r"No focus, no verifier\textsuperscript{a}"),
        ),
    ),
)
FACTORIALS = {
    "a19_x_p1": (r"A19 $\times$ P1", ["A18", "a18_plus_p1", "A19", "P1"]),
    "proposer_focus_x_verifier_focus": (
        r"Proposer focus $\times$ verifier focus",
        ["p1_full_only", "focus_verifier_only", "focus_proposer_only", "P1"],
    ),
    "focus_x_verifier": (
        r"Focus $\times$ independent verifier",
        ["no_focus_no_verifier", "p1_full_only", "p1_frozen_proposals_no_verifier", "P1"],
    ),
}
EXPECTED_ARMS = {
    name for groups in (STAGE_GROUPS, MECHANISM_GROUPS) for _, rows in groups for name, _ in rows
}
FILES = (
    "locomo_extension_stages.tex",
    "locomo_extension_mechanisms.tex",
    "locomo_extension_interactions.tex",
)
EXPORT_MANIFEST = "locomo_extension_tables_manifest.json"


def read(path):
    def invalid_constant(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=invalid_constant)


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, name, lower=0.0, upper=1.0):
    require(type(value) in (int, float) and math.isfinite(value), f"Invalid numeric {name}")
    require(lower <= value <= upper, f"{name} outside [{lower}, {upper}]")
    return value


def integer(value, name, expected=None):
    require(type(value) is int and value >= 0, f"Invalid integer {name}")
    if expected is not None:
        require(value == expected, f"Unexpected {name}: {value} != {expected}")
    return value


def validate_report(report):
    """Reject inconsistent denominators, missing arms, and progress-only statistics."""
    require(
        isinstance(report, dict) and report.get("status") == "complete",
        "Only a complete formal analysis can be exported",
    )
    require(report.get("pending_experiments") == [], "The analysis still has pending experiments")
    require(
        report.get("new_model_calls") == 0 and report.get("independent_test_set") is False,
        "Unexpected analysis scope",
    )
    require(
        report.get("bootstrap") == {"samples": 50000, "seed": 20260916},
        "The formal analysis must use the frozen 50000-resample bootstrap",
    )
    variants = report.get("variants", {})
    require(set(variants) == EXPECTED_ARMS, "The formal analysis must contain all 18 fixed arms")
    for name, run in variants.items():
        for field, expected in (
            ("n_questions", 1986),
            ("n_conversations", 10),
            ("n_cat1_4", 1540),
            ("n_cat5", 446),
            ("empty_reference_denominator", 444),
            ("nonempty_reference_denominator", 1542),
        ):
            integer(run.get(field), f"{name}.{field}", expected)
        audit = run.get("audit", {})
        require(audit.get("status") == "complete", f"Incomplete arm: {name}")
        for field, expected in (
            ("n_expected", 1986),
            ("n_rows", 1986),
            ("n_successful", 1986),
            ("n_missing", 0),
            ("answer_failures", 0),
            ("judge_failures", 0),
            ("review_request_failures", 0),
        ):
            integer(audit.get(field), f"{name}.audit.{field}", expected)
        for metric in METRICS:
            number(run.get("metrics", {}).get(metric), f"{name}.{metric}")
        counts = run.get("refusal_counts", {})
        for field in ("true_positive", "false_positive", "false_negative", "true_negative"):
            integer(counts.get(field), f"{name}.{field}")
        require(
            counts["true_positive"] + counts["false_negative"] == 444,
            f"Empty-reference counts do not total 444: {name}",
        )
        require(
            counts["false_positive"] + counts["true_negative"] == 1542,
            f"Nonempty-reference counts do not total 1542: {name}",
        )
        require(isinstance(run.get("provenance"), dict), f"Missing provenance: {name}")
        digest = run["provenance"].get("sha256")
        require(isinstance(digest, str) and len(digest) == 64, f"Missing result SHA-256: {name}")
    require(set(report.get("factorials", {})) == set(FACTORIALS), "Missing factorial design")
    for name, (_, order) in FACTORIALS.items():
        design = report["factorials"][name]
        require(
            design.get("full_inventory_comparison") is True, f"Partial factorial comparison: {name}"
        )
        require(
            design.get("arm_order") == order and design.get("arms") == order,
            f"Factorial arms are not in the frozen 00,01,10,11 order: {name}",
        )
        for field, expected in (
            ("n_questions", 1986),
            ("n_conversations", 10),
            ("n_ordinary_qa", 1540),
        ):
            integer(design.get(field), f"{name}.{field}", expected)
        bootstrap = design.get("bootstrap", {})
        require(
            bootstrap
            == {
                "unit": "paired_whole_conversation",
                "samples": 50000,
                "seed": 20260916,
                "all_four_arms_share_each_resample": True,
            },
            f"Unexpected factorial bootstrap: {name}",
        )
        contrast = design.get("contrasts", {}).get("interaction", {})
        require(
            contrast.get("weights_in_arm_order") == [1, -1, -1, 1],
            f"Unexpected interaction definition: {name}",
        )
        for metric in METRICS[:2]:
            stat = contrast.get("metrics", {}).get(metric, {})
            number(stat.get("delta"), f"{name}.{metric}.delta", -2, 2)
            limits = stat.get("ci95")
            require(
                isinstance(limits, list) and len(limits) == 2,
                f"Missing interaction confidence interval: {name}.{metric}",
            )
            for index, value in enumerate(limits):
                number(value, f"{name}.{metric}.ci95[{index}]", -2, 2)
            require(limits[0] <= limits[1], f"Reversed confidence interval: {name}.{metric}")
            integer(stat.get("valid_bootstrap_samples"), f"{name}.valid_bootstrap_samples", 50000)
    return report


def load_verified_report(directory):
    directory = directory.resolve()
    manifest_path = directory / "manifest.json"
    summary_path = directory / "metric_summary.json"
    manifest = read(manifest_path)
    require(
        manifest.get("status") == "complete" and manifest.get("pending_experiments") == [],
        "Analysis manifest is incomplete",
    )
    checked = {str(manifest_path): sha(manifest_path)}
    outputs = manifest.get("outputs", {})
    require(
        {"metric_summary.json", "factorial_summary.json", "per_question_metrics.json"}
        <= outputs.keys(),
        "Analysis manifest is missing required output hashes",
    )
    for filename, digest in outputs.items():
        relative = Path(filename)
        require(
            not relative.is_absolute() and ".." not in relative.parts,
            "Analysis output hashes must use relative paths",
        )
        path = directory / relative
        actual = sha(path)
        require(actual == digest, f"Analysis output hash differs: {filename}")
        checked[str(path)] = actual
    report = validate_report(read(summary_path))
    require(
        read(directory / "factorial_summary.json") == report["factorials"],
        "Separate factorial output differs from the metric summary",
    )
    require(
        set(manifest.get("inputs", {})) == EXPECTED_ARMS,
        "Analysis manifest does not identify every fixed result input",
    )
    for name, run in report["variants"].items():
        source = run["provenance"]
        require(source == manifest["inputs"][name], f"Analysis input provenance differs: {name}")
        path = Path(source["path"]).resolve()
        actual = sha(path)
        require(actual == source["sha256"], f"Result source changed since analysis: {name}")
        checked[str(path)] = actual
        if source.get("manifest_path"):
            source_manifest = Path(source["manifest_path"]).resolve()
            actual = sha(source_manifest)
            require(actual == source["manifest_sha256"], f"Runner manifest changed: {name}")
            checked[str(source_manifest)] = actual
    for filename, field in (
        ("analysis_plan.json", "analysis_plan_sha256"),
        ("PROTOCOL.md", "protocol_sha256"),
    ):
        path = directory.parent / filename
        actual = sha(path)
        require(actual == manifest.get(field), f"Frozen {filename} differs from formal analysis")
        checked[str(path)] = actual
    plan = read(directory.parent / "analysis_plan.json")["plan"]
    require(set(plan["input_paths"]) == EXPECTED_ARMS, "Frozen plan has different experiment arms")
    require(
        plan["bootstrap"]
        == {
            "samples": 50000,
            "seed": 20260916,
            "unit": "whole_conversation",
        },
        "Frozen plan has different bootstrap settings",
    )
    for name in EXPECTED_ARMS:
        require(
            Path(plan["input_paths"][name]).resolve()
            == Path(report["variants"][name]["provenance"]["path"]).resolve(),
            f"Result input differs from the frozen plan: {name}",
        )
    return report, manifest, checked


def percent(value, signed=False):
    """One display rule for all tables: fractions to percent, two decimal places."""
    scaled = (Decimal(str(value)) * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if scaled.is_zero():
        scaled = abs(scaled)
    return format(scaled, "+.2f" if signed else ".2f")


def metric_cells(run):
    return [
        *(percent(run["metrics"][metric]) for metric in METRICS),
        str(run["refusal_counts"]["true_positive"]),
        str(run["refusal_counts"]["false_positive"]),
    ]


def begin_table(caption, label, columns):
    return [
        "% Generated from a complete, hash-verified LoCoMo mechanism-extension analysis.",
        "% Editable LaTeX; fixed 5.5 in width and 9 pt text, without graphic scaling.",
        r"\begin{table}[!ht]",
        r"  \centering",
        r"  \begingroup",
        r"  \fontsize{9}{10.5}\selectfont",
        r"  \setlength{\tabcolsep}{2.2pt}",
        r"  \renewcommand{\arraystretch}{1.15}",
        "  \\caption{" + caption + "}",
        "  \\label{" + label + "}",
        r"  \begin{tabular*}{5.5in}{@{\extracolsep{\fill}}" + columns + "@{}}",
        r"    \toprule",
    ]


def end_table(notes):
    return [
        r"    \bottomrule",
        r"  \end{tabular*}",
        r"  \par\vspace{3pt}",
        "  \\parbox{5.5in}{" + notes + "}",
        r"  \endgroup",
        r"\end{table}",
        "",
    ]


def main_table(report, groups, caption, label, note):
    lines = begin_table(caption, label, "p{1.90in}rrrrrr")
    lines += [
        r"      & \multicolumn{2}{c}{\shortstack{Full set\\(1,986)}}",
        r"      & \multicolumn{2}{c}{\shortstack{Nemori ordinary QA\\(1,540)}}",
        r"      & \multicolumn{2}{c}{Abstentions} \\",
        r"    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"    Configuration & \shortstack{Macro\\F1} & Judge & F1 & BLEU-1",
        r"      & \shortstack{Correct\\(/444)} & \shortstack{False\\(/1,542)} \\",
        r"    \midrule",
    ]
    for index, (group, rows) in enumerate(groups):
        if index:
            lines.append(r"    \midrule")
        lines.append(r"    \multicolumn{7}{@{}l}{\emph{" + group + r"}} \\")
        for name, title in rows:
            lines.append(
                "    " + title + " & " + " & ".join(metric_cells(report["variants"][name])) + r" \\"
            )
    metric_note = (
        r"The first four scores are percentages. Macro F1 weights the 10 conversations "
        r"equally; Judge averages three binary dimensions by question. Nemori F1 and "
        r"BLEU-1 use the pinned scorer on categories 1--4. Abstentions are counts "
        r"against empty/nonempty references. "
    )
    return "\n".join(lines + end_table(metric_note + note))


def interaction_table(report):
    lines = begin_table(
        "Paired mechanism interactions on LoCoMo (1,986 questions). "
        "Entries are percentage-point interactions with 95\\% confidence intervals.",
        "tab:locomo-extension-interactions",
        "p{2.00in}rr",
    )
    lines += [
        r"    Factors & $\Delta$ macro F1 [95\% CI] & $\Delta$ Judge [95\% CI] \\",
        r"    \midrule",
    ]
    for name, (title, _) in FACTORIALS.items():
        metrics = report["factorials"][name]["contrasts"]["interaction"]["metrics"]
        cells = []
        for key in METRICS[:2]:
            stat = metrics[key]
            cells.append(
                "$"
                + percent(stat["delta"], signed=True)
                + r"\;["
                + r",\,".join(percent(value, signed=True) for value in stat["ci95"])
                + "]$"
            )
        lines.append("    " + title + " & " + " & ".join(cells) + r" \\")
    return "\n".join(
        lines
        + end_table(
            r"Interactions are $Y_{11}-Y_{10}-Y_{01}+Y_{00}$. Each of 50,000 bootstrap "
            r"draws resamples whole conversations jointly across the four arms, retaining "
            r"the macro F1 and question-weighted Judge means. Intervals condition on fixed answers "
            r"and exclude generation and repeated-Judge variability. The A19 $\times$ P1 "
            r"analysis uses previously completed arms; the verifier-off cells use frozen "
            r"proposals. LoCoMo includes development questions."
        )
    )


def render_tables(report):
    validate_report(report)
    return {
        FILES[0]: main_table(
            report,
            STAGE_GROUPS,
            "Frozen stages, parallel restoration, and component deletion on LoCoMo.",
            "tab:locomo-extension-stages",
            r"The cumulative chain is A3 $\to$ A16 $\to$ A18 $\to$ A19 $\to$ P1. "
            r"P2 is a parallel restore-only path from A19. Deletion arms reuse frozen "
            r"upstream answers and exactly equivalent downstream requests; changed "
            r"downstream requests are rerun. LoCoMo includes development questions.",
        ),
        FILES[1]: main_table(
            report,
            MECHANISM_GROUPS,
            "Evidence and verification ablations of P1 on LoCoMo, with frozen A19 inputs.",
            "tab:locomo-extension-mechanisms",
            r"Stage-specific focus rows retain the full history. Random focus matches "
            r"the turn count and approximately matches token length; source overlap and "
            r"length residuals remain. Focus-only exposes and resolves citations only "
            r"within visible turns. \textsuperscript{a}Fixed-proposal counterfactuals "
            r"retain proposal/citation checks and omit independent semantic verification. "
            r"Unchanged proposal requests and exact-answer Judge scores may be reused.",
        ),
        FILES[2]: interaction_table(report),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Explicit destination for three .tex files and their source manifest",
    )
    args = parser.parse_args(argv)
    source = args.analysis_dir.resolve()
    output = args.output_dir.resolve()
    require(
        output != source and output not in source.parents,
        "Table output must be separate from the source analysis directory",
    )
    report, source_manifest, checked = load_verified_report(source)
    tables = render_tables(report)
    for path, digest in checked.items():
        require(sha(path) == digest, f"Input changed during table rendering: {path}")
    output.mkdir(parents=True, exist_ok=True)
    for filename, contents in tables.items():
        (output / filename).write_text(contents, encoding="utf-8")
    manifest = {
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "new_model_calls": 0,
        "new_scores_computed": 0,
        "source_analysis": str(source),
        "source_analysis_manifest_sha256": sha(source / "manifest.json"),
        "generator_sha256": sha(__file__),
        "font_size_pt": FONT_PT,
        "table_width_in": WIDTH_IN,
        "scaling_used": False,
        "rounding": "fractions x 100; two decimal places, ROUND_HALF_UP",
        "stage_row_order": [name for _, rows in STAGE_GROUPS for name, _ in rows],
        "mechanism_row_order": [name for _, rows in MECHANISM_GROUPS for name, _ in rows],
        "interaction_row_order": list(FACTORIALS),
        "metric_column_order": [*METRICS, "correct_abstentions_count", "false_abstentions_count"],
        "denominators": {
            "full_set": 1986,
            "ordinary_qa": 1540,
            "empty_reference": 444,
            "nonempty_reference": 1542,
        },
        "source_inputs": source_manifest["inputs"],
        "verified_file_sha256": checked,
        "rendered_cells": {name: metric_cells(run) for name, run in report["variants"].items()},
        "outputs": {filename: sha(output / filename) for filename in tables},
    }
    (output / EXPORT_MANIFEST).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Exported three editable tables and {EXPORT_MANIFEST} to {output}", flush=True)
    return manifest


if __name__ == "__main__":
    main()
