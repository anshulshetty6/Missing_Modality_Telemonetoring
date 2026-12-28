"""Reliability assessment module separating signal quality from model confidence.

Combines modality availability, technical signal quality, data completeness,
and (optionally) predictive uncertainty to determine whether an experimental
output is permitted or must be withheld.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

from src.signal_quality import ModalityQualityReport, QualityStatus


class ReliabilityOutcome(str, Enum):
    RELIABLE_ANALYSIS = "RELIABLE ANALYSIS"
    DEGRADED_ANALYSIS = "DEGRADED ANALYSIS"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT INFORMATION"
    SYSTEM_UNAVAILABLE = "SYSTEM UNAVAILABLE"


class ModalityProvenance(str, Enum):
    """Explicit origin classification separating measured data from reconstructed outputs."""

    GENUINE = "GENUINE"
    DEGRADED = "DEGRADED"
    RECONSTRUCTED = "RECONSTRUCTED"
    MISSING = "MISSING"


@dataclass
class ReliabilityPolicy:
    """Configurable thresholds for evidence and reliability gating.

    Thresholds should be calibrated on validation data rather than chosen
    arbitrarily as clinical cutoffs.
    """

    min_usable_modalities: int = 1
    require_cardiac_modality: bool = True  # ECG or PPG must be usable for stress/CV inference
    min_completeness: float = 0.50
    min_quality_score: float = 0.35
    confidence_threshold: float = 0.55
    max_entropy_threshold: float = 0.95  # normalised entropy in [0, 1]
    min_reconstruction_r: float = 0.20  # minimum Pearson r for accepting a reconstructed signal as assisted evidence
    allow_reconstructed_for_analysis: bool = True


@dataclass
class ReliabilityAssessment:
    """Comprehensive reliability decision for a single multimodal window."""

    outcome: ReliabilityOutcome
    prediction_permitted: bool
    available_modalities: List[str]
    degraded_modalities: List[str]
    unavailable_modalities: List[str]
    usable_count: int
    mean_quality_score: float
    completeness: float
    reconstructed_modalities: List[str] = field(default_factory=list)
    modality_provenance: Dict[str, str] = field(default_factory=dict)
    reconstruction_suitable: Optional[bool] = None
    model_confidence: Optional[float] = None
    normalised_entropy: Optional[float] = None
    warnings: List[str] = field(default_factory=list)
    abstention_reasons: List[str] = field(default_factory=list)


def assess_reliability(
    quality_reports: Dict[str, ModalityQualityReport],
    probabilities: Optional[np.ndarray] = None,
    policy: Optional[ReliabilityPolicy] = None,
    provenance_map: Optional[Dict[str, str]] = None,
    reconstruction_metrics: Optional[Dict[str, Dict[str, float]]] = None,
) -> ReliabilityAssessment:
    """Evaluate system reliability from independent modality quality reports, optional reconstruction provenance, and model probabilities.

    Signal quality, reconstruction quality, and prediction confidence are kept strictly separate:
    - High model confidence never overrides poor or missing signal quality.
    - Reconstructed signals are never automatically treated as equivalent to genuine measurements.
    """
    pol = policy or ReliabilityPolicy()

    good_mods: List[str] = []
    degraded_mods: List[str] = []
    reconstructed_mods: List[str] = []
    unavailable_mods: List[str] = []
    mod_prov: Dict[str, str] = {}
    warnings: List[str] = []
    abstention_reasons: List[str] = []
    recon_suitable: Optional[bool] = None

    prov_in = provenance_map or {}
    recon_in = reconstruction_metrics or {}

    for mod, rep in quality_reports.items():
        if prov_in.get(mod) == "reconstructed":
            reconstructed_mods.append(mod)
            mod_prov[mod] = ModalityProvenance.RECONSTRUCTED.value
            rm = recon_in.get(mod, {})
            r_val = float(rm.get("pearson_r", 0.0)) if rm else 0.0
            mae_val = rm.get("mae")
            if not pol.allow_reconstructed_for_analysis:
                warnings.append(f"{mod.upper()} is RECONSTRUCTED (disallowed by current policy).")
                recon_suitable = False
            elif rm and r_val < pol.min_reconstruction_r:
                warnings.append(
                    f"{mod.upper()} RECONSTRUCTED quality low (Pearson r={r_val:.3f} < {pol.min_reconstruction_r:.2f})."
                )
                recon_suitable = False
            else:
                mae_txt = f", MAE={mae_val:.4f}" if mae_val is not None else ""
                warnings.append(
                    f"{mod.upper()} is RECONSTRUCTED (not genuine; r={r_val:.3f}{mae_txt}). "
                    "Treated as degraded/assisted evidence only."
                )
                if recon_suitable is None:
                    recon_suitable = True
            degraded_mods.append(mod)
            continue

        if rep.status == QualityStatus.GOOD:
            good_mods.append(mod)
            mod_prov[mod] = ModalityProvenance.GENUINE.value
        elif rep.status == QualityStatus.DEGRADED:
            degraded_mods.append(mod)
            mod_prov[mod] = ModalityProvenance.DEGRADED.value
            warnings.append(f"{mod.upper()} degraded: {'; '.join(rep.reasons)}")
        else:
            unavailable_mods.append(mod)
            mod_prov[mod] = ModalityProvenance.MISSING.value
            warnings.append(f"{mod.upper()} unavailable: {'; '.join(rep.reasons)}")

    # Usable excludes reconstructed modalities if policy forbids them or quality failed
    usable_mods = list(good_mods) + [
        m for m in degraded_mods
        if not (m in reconstructed_mods and recon_suitable is False)
    ]
    usable_count = len(usable_mods)

    # Mean quality and completeness computed over all configured modalities
    all_scores = [rep.score for rep in quality_reports.values()]
    all_completeness = [1.0 - rep.missing_ratio for rep in quality_reports.values()]
    mean_quality = float(np.mean(all_scores)) if all_scores else 0.0
    completeness = float(np.mean(all_completeness)) if all_completeness else 0.0

    # Usable-only quality for checking if remaining sensors are healthy
    usable_quality = (
        float(np.mean([quality_reports[m].score for m in usable_mods]))
        if usable_mods
        else 0.0
    )

    # Optional model uncertainty metrics (kept separate from SQA)
    model_conf: Optional[float] = None
    norm_entropy: Optional[float] = None
    if probabilities is not None and len(probabilities) > 0:
        probs = np.asarray(probabilities, dtype=np.float64)
        probs = np.clip(probs, 1e-12, 1.0)
        probs = probs / np.sum(probs)
        model_conf = float(np.max(probs))
        n_classes = len(probs)
        if n_classes > 1:
            ent = -float(np.sum(probs * np.log(probs)))
            norm_entropy = float(ent / np.log(n_classes))
        else:
            norm_entropy = 0.0

    # 1. Total sensor failure
    if usable_count == 0:
        abstention_reasons.append("All sensor modalities are UNAVAILABLE.")
        return ReliabilityAssessment(
            outcome=ReliabilityOutcome.SYSTEM_UNAVAILABLE,
            prediction_permitted=False,
            available_modalities=good_mods,
            degraded_modalities=degraded_mods,
            unavailable_modalities=unavailable_mods,
            usable_count=0,
            mean_quality_score=mean_quality,
            completeness=completeness,
            reconstructed_modalities=reconstructed_mods,
            modality_provenance=mod_prov,
            reconstruction_suitable=recon_suitable,
            model_confidence=model_conf,
            normalised_entropy=norm_entropy,
            warnings=warnings,
            abstention_reasons=abstention_reasons,
        )

    # 2. Minimum evidence checks (independent of model confidence)
    if usable_count < pol.min_usable_modalities:
        abstention_reasons.append(
            f"Only {usable_count} usable modality (minimum {pol.min_usable_modalities} required)."
        )

    if pol.require_cardiac_modality:
        has_cardiac = any(m in usable_mods for m in ("ecg", "ppg"))
        if not has_cardiac:
            abstention_reasons.append(
                "No usable cardiac modality (ECG or PPG) available; accelerometer alone is insufficient."
            )

    if usable_quality < pol.min_quality_score:
        abstention_reasons.append(
            f"Usable signal quality ({usable_quality:.2f}) is below minimum threshold ({pol.min_quality_score:.2f})."
        )

    if completeness < pol.min_completeness and usable_count < len(quality_reports):
        usable_comp = float(np.mean([1.0 - quality_reports[m].missing_ratio for m in usable_mods]))
        if usable_comp < pol.min_completeness:
            abstention_reasons.append(
                f"Usable modality completeness ({usable_comp * 100:.1f}%) is below {pol.min_completeness * 100:.0f}%."
            )

    # 3. Model uncertainty checks (if probabilities were provided)
    if model_conf is not None and model_conf < pol.confidence_threshold:
        abstention_reasons.append(
            f"Model confidence ({model_conf:.3f}) is below calibrated threshold ({pol.confidence_threshold:.3f})."
        )
    if norm_entropy is not None and norm_entropy > pol.max_entropy_threshold:
        abstention_reasons.append(
            f"Predictive entropy ({norm_entropy:.3f}) exceeds maximum allowed ({pol.max_entropy_threshold:.3f})."
        )

    if abstention_reasons:
        return ReliabilityAssessment(
            outcome=ReliabilityOutcome.INSUFFICIENT_INFORMATION,
            prediction_permitted=False,
            available_modalities=good_mods,
            degraded_modalities=degraded_mods,
            unavailable_modalities=unavailable_mods,
            usable_count=usable_count,
            mean_quality_score=mean_quality,
            completeness=completeness,
            reconstructed_modalities=reconstructed_mods,
            modality_provenance=mod_prov,
            reconstruction_suitable=recon_suitable,
            model_confidence=model_conf,
            normalised_entropy=norm_entropy,
            warnings=warnings,
            abstention_reasons=abstention_reasons,
        )

    # 4. All evidence & confidence checks passed -> distinguish RELIABLE vs DEGRADED
    # Reconstructed signals NEVER yield RELIABLE_ANALYSIS as if all signals were genuine.
    if not degraded_mods and not unavailable_mods and not reconstructed_mods:
        outcome = ReliabilityOutcome.RELIABLE_ANALYSIS
    else:
        outcome = ReliabilityOutcome.DEGRADED_ANALYSIS

    return ReliabilityAssessment(
        outcome=outcome,
        prediction_permitted=True,
        available_modalities=good_mods,
        degraded_modalities=degraded_mods,
        unavailable_modalities=unavailable_mods,
        usable_count=usable_count,
        mean_quality_score=mean_quality,
        completeness=completeness,
        reconstructed_modalities=reconstructed_mods,
        modality_provenance=mod_prov,
        reconstruction_suitable=recon_suitable,
        model_confidence=model_conf,
        normalised_entropy=norm_entropy,
        warnings=warnings,
        abstention_reasons=[],
    )
