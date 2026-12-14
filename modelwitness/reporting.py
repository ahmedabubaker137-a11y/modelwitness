"""Portable reports generated from actual audit dictionaries."""

import hashlib
import json
import math
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from html import escape
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np


def assemble_audit_report(
    auditor,
    X=None,
    y=None,
    groups=None,
    max_verifications=20,
    stress_severity=0.1,
    monitor_history=None,
):
    """Run and collect versioned audit evidence using a fitted SDK auditor.

    Verification and explanation computations use the explicitly reported first
    `max_verifications` input rows; predictive/stress/fairness diagnostics use the
    complete supplied evaluation batch. Missing labels/groups yield unavailable
    sections, never fabricated metrics. The caller must supply untouched cases
    to support evaluation claims.
    """
    if not isinstance(max_verifications, int) or not 1 <= max_verifications <= 100:
        raise ValueError("max_verifications must be in 1..100")
    if X is None:
        X = auditor.X_test_
        if y is None:
            y = np.asarray(auditor.classes_)[auditor.y_test_.astype(int)]
    frame = auditor._frame(X)
    if y is not None and len(y) != len(frame):
        raise ValueError("Evaluation labels differ from input length")
    if groups is not None and len(groups) != len(frame):
        raise ValueError("Group labels differ from input length")
    from .failures import failure_audit

    sample = frame.head(max_verifications)
    verifications = auditor.verify(sample)
    if isinstance(verifications, dict):
        verifications = [verifications]
    verified = [bool(v.get("verified_reasons")) for v in verifications]
    supported = [bool(v.get("empirically_supported_reasons")) for v in verifications]
    drift = auditor.detect_drift(frame)
    # Recompute the reported verification flags if the population check detects shift.
    if drift["shifted"]:
        verifications = auditor.verify(sample, shifted=True)
        if isinstance(verifications, dict):
            verifications = [verifications]
        verified = [bool(v.get("verified_reasons")) for v in verifications]
        supported = [bool(v.get("empirically_supported_reasons")) for v in verifications]
    truth = None if y is None else (np.asarray(y) == auditor.classes_[1]).astype(int)
    failures = failure_audit(
        auditor.deployed_model_.predict_proba,
        frame,
        y=truth,
        groups=groups,
        reference=auditor.X_train_,
        reference_labels=auditor.y_train_,
        comparison_predictors=[
            auditor.models_[name].predict_proba for name in auditor.eligible_models_
        ],
        seed=auditor.random_state,
        repeats=199,
    )
    fairness: dict[str, Any] = (
        auditor.evaluate_fairness(frame, y, groups, alpha=1-auditor.config.confidence_level)
        if y is not None and groups is not None
        else {
            "status": "unavailable",
            "reason": "Both evaluation labels and protected-group labels are required",
        }
    )
    group_evidence: list[dict[str, Any]] = []
    if groups is not None:
        from .stats import binomial_bounds
        sample_groups = list(groups)[: len(verifications)]
        group_count = len(set(sample_groups))
        family_alpha = 1-auditor.config.confidence_level
        for group in dict.fromkeys(sample_groups):
            indices = [i for i, g in enumerate(sample_groups) if g == group]
            feature_names = [f["feature"] for f in verifications[0]["features"]]
            group_evidence.append(
                {
                    "group": str(group),
                    "n_audited": len(indices),
                    "small_sample": len(indices) < 20,
                    "confidence_level": auditor.config.confidence_level,
                    "formal_verification_coverage": float(np.mean([verified[i] for i in indices])),
                    "empirical_support_coverage": float(np.mean([supported[i] for i in indices])),
                    "formal_coverage_count": sum(verified[i] for i in indices),
                    "empirical_coverage_count": sum(supported[i] for i in indices),
                    "formal_coverage_interval": list(binomial_bounds(sum(verified[i] for i in indices), len(indices), family_alpha/(2*group_count))),
                    "empirical_coverage_interval": list(binomial_bounds(sum(supported[i] for i in indices), len(indices), family_alpha/(2*group_count))),
                    "feature_mean_model_support": {
                        feature: float(
                            np.mean(
                                [
                                    next(
                                        f["model_support"]
                                        for f in verifications[i]["features"]
                                        if f["feature"] == feature
                                    )
                                    for i in indices
                                ]
                            )
                        )
                        for feature in feature_names
                    },
                    "scope": "Descriptive first-row audit subset; not a population fairness guarantee",
                    "interval_scope": "Simultaneous exact group coverage intervals require independent identically distributed cases within each group; convenience/stratified evaluation subsets remain descriptive",
                }
            )
            evidence = group_evidence[-1]
            radius = math.sqrt(math.log(2*group_count*len(feature_names)/family_alpha)/(2*len(indices)))
            evidence['feature_mean_model_support_interval'] = {
                feature: [max(0., mean-radius), min(1., mean+radius)]
                for feature, mean in evidence['feature_mean_model_support'].items()}
            evidence['support_interval_scope'] = 'Simultaneous bounded-mean Hoeffding intervals under independent cases; not confidence over the theoretical model class'
        if truth is not None:
            from .analytics import fairness_report
            fairness['explanation_coverage'] = fairness_report(truth[:len(verifications)],
                auditor.deployed_model_.predict(sample), sample_groups, coverage=supported, alpha=family_alpha)
            fairness['explanation_coverage']['selection'] = 'Same explicitly selected audit subset as group explanation reliability'
    counterfactuals = []
    for i in range(min(3, len(sample))):
        try:
            counterfactuals.append(
                {
                    "row": i,
                    "result": auditor.counterfactual(
                        sample.iloc[[i]], interpolation_steps=5, min_diversity=0.25
                    ),
                }
            )
        except ValueError as exc:
            counterfactuals.append({"row": i, "status": "unavailable", "reason": str(exc)})
    packages = {}
    for package in ("modelwitness", "numpy", "scipy", "pandas", "scikit-learn"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "source checkout"
    models = []
    for name, model in auditor.models_.items():
        parameters = model.pipeline.get_params(deep=True)
        canonical = json.dumps(parameters, sort_keys=True, default=str)
        models.append(
            {
                "name": name,
                "model_version_sha256": hashlib.sha256(
                    (auditor.dataset_sha256_ + canonical).encode()
                ).hexdigest(),
                "version_scope": "Configuration and dataset fingerprint, not a serialized learned-parameter digest",
                "parameters": canonical,
                "probability_calibrated": model.calibrator is not None,
            }
        )
    return {
        "title": "ModelWitness audit",
        "algorithm": "ERE-0.1",
        "experiment_id": auditor.experiment_id_,
        "timestamp": datetime.now(UTC).isoformat(),
        "dataset_sha256": auditor.dataset_sha256_,
        "evaluation_sha256": hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
        "dataset": {
            "evaluation_rows": len(frame),
            "features": len(frame.columns),
            "training_quality": auditor.quality_,
        },
        "provenance": {
            "seed": auditor.random_state,
            "algorithm_config": asdict(auditor.config),
            "performance_tolerance": auditor.performance_tolerance,
            "preprocessing": dict(auditor.preprocessing),
            "training_diagnostics": auditor.training_diagnostics_,
            "packages": packages,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "model_versions": models,
        },
        "performance": auditor.evaluate(frame, y)
        if y is not None
        else {"status": "unavailable", "reason": "Evaluation labels not supplied"},
        "models": auditor.compare_models(),
        "explanations": auditor.explain(sample),
        "verification": verifications,
        "verification_coverage": {
            "audited_rows": len(verifications),
            "evaluation_rows": len(frame),
            "selection": "First max_verifications rows; descriptive subset",
            "formal": float(np.mean(verified)),
            "empirical": float(np.mean(supported)),
            "abstention": float(1 - np.mean(verified)),
        },
        "fairness": fairness,
        "group_explanation_reliability": group_evidence,
        "stress": auditor.stress_test(frame, y, severity=stress_severity),
        "drift": drift,
        "counterfactuals": counterfactuals,
        "failure_discovery": failures,
        "monitoring_history": monitor_history.history()
        if monitor_history is not None
        else {"status": "unavailable", "reason": "No monitoring history supplied"},
        "assumptions": [
            "Frozen predictors and policies; untouched evaluation cases for population claims",
            "Compatible feature definitions and reference distributions",
            "Protected groups supplied by caller; sample audit coverage is descriptive",
        ],
        "limitations": [
            "Technical demonstration; no causal, regulatory or universal safety claim",
            "SDK collection produces empirical evidence rather than iid certification",
            "Marginal replacement can leave the data manifold",
            "No integrated selective-risk guarantee without additional independent labeled calibration cases",
        ],
    }


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_report(report, output_path, format=None):
    """Write JSON, escaped HTML or a paginated PDF. Existing paths are replaced."""
    if not isinstance(report, dict):
        raise TypeError("report must be a dictionary")
    path = Path(output_path)
    kind = (format or path.suffix.lstrip(".")).lower()
    if kind not in {"json", "html", "pdf"}:
        raise ValueError("Supported formats are json, html, pdf")
    result = dict(report)
    result.setdefault("report_generated_at", datetime.now(UTC).isoformat())
    result.setdefault(
        "report_scope",
        "Technical demonstration. Evidence applies only to the stated dataset, models and assumptions.",
    )
    # Round-trip rejects NaN/Infinity and ensures all formats contain the same data.
    encoded = json.dumps(
        result, indent=2, ensure_ascii=True, allow_nan=False, default=_json_default
    )
    result = json.loads(encoded)
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "json":
        path.write_text(encoded + "\n", encoding="utf-8")
    elif kind == "html":
        sections = "".join(
            f"<section><h2>{escape(str(k).replace('_', ' ').title())}</h2><pre>{escape(json.dumps(v, indent=2, ensure_ascii=True))}</pre></section>"
            for k, v in result.items()
        )
        path.write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ModelWitness audit</title><style>body{font:16px system-ui;color:#162335;max-width:1000px;margin:2rem auto;padding:0 1rem}h1{border-bottom:3px solid #1c6780;padding-bottom:1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f5f8;padding:1rem;font-size:14px}section{break-inside:avoid}h2{font-size:20px}</style><h1>ModelWitness audit report</h1>'
            + sections
            + "</html>",
            encoding="utf-8",
        )
    else:
        try:
            from reportlab.lib import colors
            from reportlab.lib.enums import TA_LEFT
            from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
            from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        except ImportError as exc:
            raise ImportError("PDF reports require modelwitness[reports] (reportlab)") from exc
        styles = getSampleStyleSheet()
        styles["BodyText"].alignment = TA_LEFT
        styles["BodyText"].fontSize, styles["BodyText"].leading = 9, 13
        styles.add(ParagraphStyle("TableCell", parent=styles["BodyText"], fontSize=8, leading=10))
        styles["Heading2"].spaceBefore = 12
        styles["Heading2"].spaceAfter = 6

        def display(value):
            if value is None:
                return "Unavailable"
            if isinstance(value, float):
                return f"{value:.6g}"
            if isinstance(value, list) and all(not isinstance(v, (list, dict)) for v in value):
                return ", ".join(display(v) for v in value) or "None"
            return str(value)

        def label(value):
            return str(value).replace("_", " ")

        def paragraph(value, style="BodyText"):
            return Paragraph(escape(display(value)), styles[style])

        story = [Paragraph("ModelWitness audit report", styles["Title"])]
        story.append(
            paragraph(
                "Summary of computed evidence. Raw attribution tensors and full diagnostic fields are retained in the paired JSON report; they are omitted from this PDF."
            )
        )
        story.append(Spacer(1, 8))

        def table(headers, rows, widths):
            cells = [[paragraph(v, "TableCell") for v in row] for row in [headers, *rows]]
            grid = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
            grid.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eff4")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#173b51")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#8299ac")),
                        ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#d7e0e8")),
                    ]
                )
            )
            story.append(grid)

        raw_fields = {
            "all_attributions",
            "attributions",
            "raw_attributions",
            "sampling_contract",
            "parameters",
        }

        def add_value(value, prefix=""):
            if isinstance(value, dict):
                for key, val in value.items():
                    if key in raw_fields:
                        continue
                    if isinstance(val, (dict, list)):
                        if isinstance(val, list) and all(
                            not isinstance(v, (dict, list)) for v in val
                        ):
                            story.append(paragraph(prefix + label(key) + ": " + display(val)))
                        else:
                            story.append(paragraph(prefix + label(key), "Heading3"))
                            add_value(val)
                    else:
                        story.append(paragraph(prefix + label(key) + ": " + display(val)))
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    add_value(item, f"{i + 1}. ")
                    story.append(Spacer(1, 3))
            else:
                story.append(paragraph(prefix + display(value)))

        provenance = {
            k: v
            for k, v in result.items()
            if k
            not in {
                "performance",
                "verification",
                "models",
                "quality",
                "stress",
                "stress_test",
                "fairness",
                "drift",
                "counterfactuals",
                "failure_discovery",
                "monitoring_history",
                "explanations",
                "verification_coverage",
                "group_explanation_reliability",
                "cohort_verifications",
                "monitoring",
                "failures",
            }
            and k not in raw_fields
        }
        story.append(paragraph("Audit scope and provenance", "Heading2"))
        add_value(provenance)

        performance = result.get("performance")
        if (
            isinstance(performance, dict)
            and performance
            and all(isinstance(v, dict) for v in performance.values())
        ):
            story.append(paragraph("Predictive performance", "Heading2"))
            metrics = ["accuracy", "auroc", "f1", "brier"]
            table(
                ["Model", "Accuracy", "AUROC", "F1", "Brier"],
                [
                    [label(name), *[display(values.get(m)) for m in metrics]]
                    for name, values in performance.items()
                ],
                [191, 80, 80, 80, 80],
            )
            story.append(
                paragraph(
                    "Brier score is lower for better probability forecasts. Full precision, recall and log-loss values remain in JSON."
                )
            )
        elif performance is not None:
            story.append(paragraph("Predictive performance", "Heading2"))
            add_value(performance)

        verification = result.get("verification")
        audits = (
            verification
            if isinstance(verification, list)
            else [verification]
            if isinstance(verification, dict)
            else []
        )
        for index, audit in enumerate(audits):
            story.append(
                paragraph(
                    "Explanation verification"
                    + (f" - case {index + 1}" if len(audits) > 1 else ""),
                    "Heading2",
                )
            )
            fields = [
                "status",
                "inference",
                "prediction",
                "probability",
                "summary_score",
                "eligible_agreeing_models",
                "models_total",
                "perturbation_draws",
                "deployed_model",
                "temporal_evidence_available",
                "shifted",
                "human_review_recommended",
            ]
            summary = [f"{label(key)}: {display(audit[key])}" for key in fields if key in audit]
            for offset in range(0, len(summary), 3):
                story.append(paragraph(" | ".join(summary[offset : offset + 3])))
            story.append(
                paragraph(
                    "The summary score is descriptive, not a calibrated probability. Unavailable bounds do not establish statistical verification."
                )
            )
            features = audit.get("features", [])
            if features and all(isinstance(feature, dict) for feature in features):

                def support(feature, prefix):
                    return (
                        display(feature.get(prefix + "_support"))
                        + " / "
                        + display(feature.get(prefix + "_lower_bound"))
                    )

                table(
                    [
                        "Feature",
                        "Signed effect",
                        "Model rate / LCB",
                        "Perturbation rate / LCB",
                        "Deletion fidelity",
                        "Feature status",
                    ],
                    [
                        [
                            feature.get("feature"),
                            feature.get("attribution"),
                            support(feature, "model"),
                            support(feature, "perturbation"),
                            "Pass" if feature.get("fidelity_pass") else "Fail",
                            label(feature.get("status", "Unavailable")),
                        ]
                        for feature in features
                    ],
                    [50, 64, 89, 89, 62, 157],
                )
                grouped_reasons: dict[str, list[str]] = {}
                for feature in features:
                    for reason in feature.get("reasons", []):
                        grouped_reasons.setdefault(reason, []).append(str(feature.get("feature")))
                if grouped_reasons:
                    story.append(paragraph("Reasons withheld", "Heading3"))
                    for reason, names in grouped_reasons.items():
                        story.append(paragraph(", ".join(names) + ": " + str(reason)))
            config = audit.get("config")
            if isinstance(config, dict):
                story.append(paragraph("Verification configuration", "Heading3"))
                story.append(
                    paragraph("; ".join(f"{label(k)}={display(v)}" for k, v in config.items()))
                )
            for key in ("assumptions", "limitations"):
                if audit.get(key):
                    story.append(paragraph(label(key).title(), "Heading3"))
                    add_value(audit[key])
        if verification is not None and not audits:
            story.append(paragraph("Verification", "Heading2"))
            add_value(verification)
        models = result.get("models")
        if isinstance(models, list) and models:
            story.append(paragraph("Validation model selection", "Heading2"))
            table(
                ["Model", "Validation accuracy", "Validation AUROC", "Role"],
                [
                    [
                        label(m.get("name")),
                        m.get("validation", {}).get("accuracy"),
                        m.get("validation", {}).get("auroc"),
                        "Deployed"
                        if m.get("deployed")
                        else "Eligible"
                        if m.get("eligible")
                        else "Outside tolerance",
                    ]
                    for m in models
                ],
                [125, 115, 115, 156],
            )
        for key in (
            "quality",
            "explanations",
            "verification_coverage",
            "stress",
            "stress_test",
            "fairness",
            "group_explanation_reliability",
            "drift",
            "counterfactuals",
            "failure_discovery",
            "monitoring_history",
        ):
            if key == "stress_test" and "stress" in result:
                continue
            if key in result:
                story.append(paragraph(label(key).title(), "Heading2"))
                add_value(result[key])

        def footer(canvas, doc):
            canvas.saveState()
            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(colors.HexColor("#52647a"))
            canvas.drawString(42, 24, "ModelWitness | Statistical verification of explanations")
            canvas.drawRightString(doc.pagesize[0] - 42, 24, str(doc.page))
            canvas.restoreState()

        SimpleDocTemplate(
            str(path),
            title="ModelWitness audit report",
            author="ModelWitness",
            leftMargin=42,
            rightMargin=42,
            topMargin=42,
            bottomMargin=42,
        ).build(story, onFirstPage=footer, onLaterPages=footer)
    return path
