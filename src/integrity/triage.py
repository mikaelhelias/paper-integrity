# SPDX-License-Identifier: AGPL-3.0-or-later
"""Combine findings into a review priority with stated reasons and coherence clusters.

No fraud score: the priority only says how soon a person should look at the paper, and
coherence clusters group corroborating signals (e.g. image manipulation, fabrication,
stealth attack, statistical errors) separately from standalone stylistic signals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .model import Finding, Strength

PRIORITIES = ("none", "low", "medium", "high")

# Corroborating integrity clusters: name -> (human label, categories)
CLUSTERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "stealth_attack": (
        "stealth attack / hidden instructions",
        ("prompt_injection", "visible_instruction", "hidden_text"),
    ),
    "image_manipulation": (
        "image manipulation",
        ("image_duplication", "background_edit", "image_reuse_across_papers", "blot_background_painted",
         "blot_background_cloned", "blot_background_reuse"),
    ),
    "fabrication": (
        "text, reagent, and provenance anomalies",
        (
            "leftover_chatbot_text",
            "residual_prompt",
            "tortured_phrases",
            "tortured_phrases_in_references",
            "reference_not_found",
            "reference_mismatch",
            "reference_identifier_error",
            "ai_image_metadata",
            "misidentified_cell_line",
            "text_reuse_across_papers",
            "values_reused_across_papers",
            "reagent_sequence_error",
            "provenance_anomaly",
            "provenance_cluster",
            "pubpeer_comment_on_paper",
            "prng_generated_data",
        ),
    ),
    "study_approval": (
        "study approval and registration",
        ("approval_number_reuse", "trial_registration_mismatch"),
    ),
    "statistical_errors": (
        "statistical / numerical inconsistencies",
        ("statistical_inconsistency", "numerical_inconsistency"),
    ),
    "stylistic_ai": (
        "LLM-like writing style",
        ("ai_text",),
    ),
}
_CLUSTER_OF = {cat: name for name, (_, cats) in CLUSTERS.items() for cat in cats}


@dataclass
class Triage:
    priority: str
    reasons: list[str] = field(default_factory=list)
    clusters: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"priority": self.priority, "reasons": self.reasons, "clusters": self.clusters}


def _build_clusters(graded: list[Finding]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Finding]] = {}
    for f in graded:
        cname = _CLUSTER_OF.get(f.category)
        if cname:
            grouped.setdefault(cname, []).append(f)
    out: list[dict[str, Any]] = []
    for cname, items in grouped.items():
        label, _ = CLUSTERS[cname]
        detectors = sorted({f.tool or f.detector for f in items})
        categories = sorted({f.category for f in items})
        top = max(items, key=lambda f: f.strength.rank).strength
        corroborated = cname != "stylistic_ai" and len(detectors) >= 2
        out.append({
            "name": cname,
            "label": label,
            "detectors": detectors,
            "categories": categories,
            "findings": len(items),
            "max_strength": top.value,
            "corroborated": corroborated,
        })
    out.sort(key=lambda c: (not c["corroborated"], -Strength(c["max_strength"]).rank, c["name"]))
    return out


def triage(findings: list[Finding]) -> Triage:
    graded = sorted((f for f in findings if f.strength != Strength.INFO), key=lambda f: -f.strength.rank)
    strong = [f for f in graded if f.strength == Strength.STRONG]
    moderate_detectors = {f.detector for f in graded if f.strength.rank >= Strength.MODERATE.rank}
    clusters = _build_clusters(graded)

    if strong or len(moderate_detectors) >= 2:
        priority = "high"
    elif moderate_detectors:
        priority = "medium"
    elif graded:
        priority = "low"
    else:
        priority = "none"

    reasons = [f"{f.title} ({f.location.describe()}) [{f.strength.value}]" for f in graded]
    for c in clusters:
        if c["corroborated"]:
            reasons.append(f"Corroborating signals in {c['label']}: {', '.join(c['detectors'])}")

    disclosure = next((f for f in findings if f.category == "ai_disclosure"), None)
    ai_signals = any(f.category in ("leftover_chatbot_text", "residual_prompt") for f in graded)
    if ai_signals and disclosure is not None and disclosure.details.get("status") in ("absent", "none_declared"):
        reasons.append(
            "Chatbot text found but the paper "
            + ("declares that no AI was used" if disclosure.details["status"] == "none_declared" else "has no AI-use disclosure")
        )
    ai_style = any(f.category == "ai_text" for f in graded)
    if ai_style and not ai_signals and disclosure is not None and disclosure.details.get("status") in ("absent", "none_declared"):
        reasons.append(
            "Wording typical of LLM-edited text but the paper "
            + ("declares that no AI was used" if disclosure.details["status"] == "none_declared" else "has no AI-use disclosure")
        )
    ai_image = any(f.category == "ai_image_metadata" for f in graded)
    if ai_image and disclosure is not None:
        status, figures = disclosure.details.get("status"), disclosure.details.get("figures")
        said = ("declares that no AI was used for its figures" if figures == "none_declared"
                else None if figures == "used"
                else "declares that no AI was used" if status == "none_declared"
                else "has no AI-use disclosure" if status == "absent"
                else "does not say so in its AI-use statement")
        if said:
            reasons.append(f"Image metadata points to AI generation but the paper {said}")
    return Triage(priority=priority, reasons=reasons, clusters=clusters)
