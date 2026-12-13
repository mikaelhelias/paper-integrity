# SPDX-License-Identifier: AGPL-3.0-or-later
"""Image provenance from metadata: AI-generator names, IPTC 'digital source type' values
saying an image was made by a trained model, generation parameters, and C2PA content
credentials, validated when the C2PA library is installed (images.credentials). China's AI-content
label (GB 45438-2025, "AIGC") and the names of files a figure was assembled from are read too, also
from the metadata record a PDF attaches to an image instead of the image file. Metadata can
be removed or written by anyone, so its absence proves nothing and its presence is a statement
to check, not proof."""
from __future__ import annotations

from ..images import locate
from ..images.captions import figure_label
from ..images.credentials import read_credentials
from ..images.meta import read_meta
from ..model import Document, Finding, Location, Strength
from ..ruleset import Rules
from ..textutil import snippet

NAME = "image_metadata"
MAX_FINDINGS = 20


def figure_location(fig, box: tuple[float, float, float, float] | None = None) -> Location:
    """Where an image (or a box in its grey-level copy) is: page and box for PDFs, file for sources."""
    if fig.source:  # an image file in a LaTeX source (pages of a PDF figure are not the paper's)
        return Location(source=fig.source, section="figure")
    if not fig.located:
        locate([fig])
    if fig.placements:
        page, (x0, y0, x1, y1) = fig.placements[0]
        bbox = (x0, y0, x1, y1)
        if box is not None and fig.gray is not None:
            h, w = fig.gray.shape
            bx0, by0, bx1, by1 = box
            sx, sy = (x1 - x0) / w, (y1 - y0) / h
            bbox = (x0 + bx0 * sx, y0 + by0 * sy, x0 + bx1 * sx, y0 + by1 * sy)
        return Location(page=page, bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                        source=fig.source, section="figure",
                        figure=figure_label(fig.origin, page, (x0, y0, x1, y1)))
    if fig.hidden_placements:
        page, bbox = fig.hidden_placements[0]
        return Location(page=page, bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                        source=fig.source, section="figure")
    return Location(source=fig.source, section="figure")


def detect(doc: Document, rules: Rules) -> list[Finding]:
    findings: list[Finding] = []
    matched: list[tuple] = []
    for fig in doc.figures:
        if len(matched) >= MAX_FINDINGS:
            break
        meta = read_meta(fig.data, fig.xmp)
        hits: list[tuple] = []
        for where, text in meta.fields():
            for pattern in rules.image_generators:
                m = pattern.regex.search(text)
                if m and pattern.id not in {h[0].id for h in hits}:
                    hits.append((pattern, where, snippet(text, m.start(), m.end())))
        if hits or meta.c2pa:
            matched.append((fig, meta, hits))
    if not matched:
        return []
    locate([fig for fig, _, _ in matched])
    for fig, meta, hits in matched:
        if len(findings) >= MAX_FINDINGS:
            break
        location = figure_location(fig)
        creds = read_credentials(fig.data, fig.ext) if meta.c2pa else None
        if creds is not None:
            findings.append(_credentials_finding(creds, hits, location, fig.ext))
            if creds["ai"] or not hits:
                continue
        if hits:
            names = [p.label for p, _, _ in hits if p.kind not in ("source_type", "source_type_possible")]
            typed = any(p.kind == "source_type" for p, _, _ in hits)
            possible = any(p.kind == "source_type_possible" for p, _, _ in hits)
            linked = all(where == "linked file name" for _, where, _ in hits)
            title = ("Image metadata marks the image as AI-generated" if typed
                     else "Image metadata says the image may be AI-generated" if possible
                     else f"Figure was assembled from a file named after an AI image generator ({', '.join(names[:2])})"
                     if linked else f"Image metadata names an AI image generator ({', '.join(names[:2])})")
            shown: dict[str, str] = {}  # one passage per metadata field: two patterns often match the same one
            for _, where, text in hits:
                shown.setdefault(where, " ".join(text.split()))
            evidence = "; ".join(f"{where}: {text}" for where, text in list(shown.items())[:3])
            findings.append(Finding(
                detector=NAME, category="ai_image_metadata",
                strength=Strength.WEAK if possible and not typed and not names else Strength.MODERATE, title=title,
                evidence=evidence, location=location,
                explanation=("The figure's metadata lists a file whose name points to an AI image generator among the "
                             "files it was assembled from. The file may be only one element of the figure, such as "
                             "an icon. Check what it was used for and whether the paper discloses it. A file name "
                             "is not proof on its own." if linked else
                             "The image file carries metadata written by an AI image generator or stating that it "
                             "was generated by AI, which can also mean that an AI tool processed an existing image. "
                             "Check whether the paper discloses this use and whether the "
                             "image is presented as data. Metadata can be edited and is not proof on its own."),
                details={"signals": [{"id": p.id, "label": p.label, "where": w} for p, w, _ in hits],
                         "generator": ", ".join(names) or None, "c2pa": bool(meta.c2pa), "format": fig.ext}))
        elif meta.c2pa:
            claim = next((s for s in meta.c2pa if "claim_generator" not in s and "/" in s and len(s) < 80), "")
            findings.append(Finding(
                detector=NAME, category="content_credentials", strength=Strength.INFO,
                title="Image carries content credentials (C2PA)", evidence=claim or "C2PA manifest present",
                location=location,
                explanation="The image has a C2PA manifest describing how it was made or edited. Its signature "
                            "was not validated here (install the images extra to validate it).",
                details={"format": fig.ext}))
    return findings[:MAX_FINDINGS]


def _credentials_finding(creds: dict, hits: list, location: Location, ext: str) -> Finding:
    """A finding from validated content credentials: AI-made (moderate), not matching the image
    (weak), or simply present and intact (info)."""
    made = "; ".join(" ".join(filter(None, [a["action"], f"by {a['software']}" if a.get("software") else None,
                                              f"({a['source_type']})" if a.get("source_type") else None]))
                     for a in creds["actions"][:3])
    signed = f"signed by {creds['signer']}" if creds.get("signer") else "signed"
    validity = ("signature intact, image unchanged since signing" if creds["intact"]
                else f"signature or image check failed ({', '.join(creds['failures'][:3]) or creds['state']})")
    evidence = "; ".join(filter(None, [f"tool: {creds['generator']}" if creds.get("generator") else None,
                                       made or None, signed, validity]))
    details = {"c2pa": creds, "format": ext,
               "signals": [{"id": p.id, "label": p.label, "where": w} for p, w, _ in hits]}
    if creds["ai"]:
        return Finding(
            detector=NAME, category="ai_image_metadata", strength=Strength.MODERATE,
            title="Content credentials say the image was made with generative AI", evidence=evidence,
            location=location, details=details,
            explanation=("The image carries C2PA content credentials whose actions declare a generative-AI source "
                         "(IPTC digital source type). Check whether the paper discloses this and whether the image "
                         "is presented as data. A valid signature shows the image is unchanged since signing; the "
                         "signer is not checked against a trust list."))
    if not creds["intact"]:
        return Finding(
            detector=NAME, category="content_credentials", strength=Strength.WEAK,
            title="Content credentials do not match the image", evidence=evidence, location=location,
            details=details,
            explanation=("The image carries C2PA content credentials, but their signature or the image hash does "
                         "not check out: the image was changed after signing, or the manifest is damaged. Often "
                         "harmless (re-saved by a publisher's pipeline), but the credentials no longer vouch for it."))
    return Finding(
        detector=NAME, category="content_credentials", strength=Strength.INFO,
        title="Image carries valid content credentials (C2PA)", evidence=evidence, location=location,
        details=details,
        explanation=("The image has C2PA content credentials whose signature checks out: the image is unchanged "
                     "since signing. They state how it was made; the signer is not checked against a trust list."))
