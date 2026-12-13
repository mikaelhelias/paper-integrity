# SPDX-License-Identifier: AGPL-3.0-or-later
"""C2PA content credentials, validated with the official C2PA library (c2pa-python, part of
the `images` extra): whether the manifest's signature holds and the image still matches it,
who signed it, what tool made the image and whether it declares itself AI-generated.

Without the library, `read_credentials` returns None and only the presence of a manifest is
known (images.meta). Signers are not checked against a trust list: a valid signature shows the
image is unchanged since signing, not that the signer is who they say."""
from __future__ import annotations

import io
import json
from typing import Any

try:
    import c2pa
except ImportError:  # optional dependency
    c2pa = None

AVAILABLE = c2pa is not None
MIME = {"jpeg": "image/jpeg", "jpg": "image/jpeg", "png": "image/png", "tif": "image/tiff", "tiff": "image/tiff",
        "webp": "image/webp", "avif": "image/avif", "heic": "image/heic", "jpx": "image/jp2", "jp2": "image/jp2"}
# IPTC digital source types that mean generative AI made the image or part of it
AI_SOURCE_TYPES = ("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia", "compositeSynthetic")
NOT_FAILURES = {"signingCredential.untrusted", "timeStamp.untrusted"}  # no trust list is configured


def _manifest_actions(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    actions = []
    for assertion in manifest.get("assertions") or []:
        if str(assertion.get("label", "")).startswith("c2pa.actions"):
            for a in (assertion.get("data") or {}).get("actions") or []:
                source = str(a.get("digitalSourceType") or "").rsplit("/", 1)[-1]
                agent = a.get("softwareAgent")
                if isinstance(agent, dict):
                    agent = agent.get("name")
                actions.append({"action": str(a.get("action", "")).replace("c2pa.", ""),
                                "source_type": source or None, "software": agent})
    return actions


def read_credentials(data: bytes, ext: str) -> dict[str, Any] | None:
    """The image's content credentials, validated, or None (no manifest, unsupported format,
    or the library is not installed)."""
    mime = MIME.get((ext or "").lower())
    if not AVAILABLE or mime is None or not data:
        return None
    try:
        with c2pa.Reader(mime, io.BytesIO(data)) as reader:
            store = json.loads(reader.json())
    except Exception:  # no manifest, or one the library cannot read
        return None
    manifests = store.get("manifests") or {}
    active = manifests.get(store.get("active_manifest") or "")
    if not active:
        return None
    statuses = store.get("validation_status") or []
    failures = [s.get("code", "") for s in statuses if s.get("code") not in NOT_FAILURES]
    actions = _manifest_actions(active)
    all_actions = list(actions)
    for key, manifest in manifests.items():
        if key != store.get("active_manifest") and isinstance(manifest, dict):
            all_actions.extend(_manifest_actions(manifest))
    generator = active.get("claim_generator") or ", ".join(
        str(g.get("name", "")) for g in active.get("claim_generator_info") or [] if isinstance(g, dict))
    signature = active.get("signature_info") or {}
    state = store.get("validation_state") or ("Invalid" if failures else "Valid")
    return {
        "state": state,
        "intact": state in ("Valid", "Trusted") and not failures,
        "failures": failures[:10],
        "generator": generator or None,
        "signer": signature.get("issuer") or signature.get("common_name"),
        "signed": signature.get("time"),
        "actions": actions[:10],
        "ai": any(a["source_type"] in AI_SOURCE_TYPES for a in all_actions),
    }
