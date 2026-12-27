"""Context-aware Agronomic AI Copilot backed by live ML pipelines & counterfactuals."""

from __future__ import annotations

import re
from typing import Any

from .agronomy_data import CROP_METADATA, FEATURE_META
from .ml_engine import (
    get_bundle,
    optimize_counterfactual,
    predict_with_intelligence,
    validate_features,
)
from .models import PredictionRecord

CROP_ALIASES = {
    "paddy": "rice",
    "corn": "maize",
    "tur": "pigeonpeas",
    "pigeon pea": "pigeonpeas",
    "pigeon peas": "pigeonpeas",
    "kidney bean": "kidneybeans",
    "kidney beans": "kidneybeans",
    "moth bean": "mothbeans",
    "moth beans": "mothbeans",
    "mung": "mungbean",
    "mung bean": "mungbean",
    "urad": "blackgram",
    "black gram": "blackgram",
    "masoor": "lentil",
    "citrus": "orange",
    "grape": "grapes",
}

_PARAM_PATTERNS = {
    "N": r"\b(?:n|nitrogen)\s*[:=]?\s*(-?\d+(?:\.\d+)?)",
    "P": r"\b(?:p|phosphorus)\s*[:=]?\s*(-?\d+(?:\.\d+)?)",
    "K": r"\b(?:k|potassium)\s*[:=]?\s*(-?\d+(?:\.\d+)?)",
    "temperature": r"\b(?:temp|temperature)\s*[:=]?\s*(-?\d+(?:\.\d+)?)",
    "humidity": r"\b(?:rh|humidity)\s*[:=]?\s*(-?\d+(?:\.\d+)?)",
    "ph": r"\b(?:ph|soil\s*ph)\s*[:=]?\s*(-?\d+(?:\.\d+)?)",
    "rainfall": r"\b(?:rain|rainfall)\s*[:=]?\s*(-?\d+(?:\.\d+)?)",
}


def _extract_inline_features(text: str, base_features: dict[str, float]) -> tuple[dict[str, float] | None, int]:
    """Extract numeric soil/weather overrides from free-form user message."""
    lowered = text.lower()
    updated = dict(base_features)
    matched_count = 0
    for key, pattern in _PARAM_PATTERNS.items():
        m = re.search(pattern, lowered)
        if m:
            updated[key] = float(m.group(1))
            matched_count += 1
    if matched_count >= 2:
        cleaned, errs = validate_features(updated)
        if cleaned and not errs:
            return cleaned, matched_count
    return None, 0


def _extract_area_ha(text: str, default_area: float) -> float:
    lowered = text.lower()
    m_ha = re.search(r"(\d+(?:\.\d+)?)\s*(?:ha|hectare|hectares)\b", lowered)
    if m_ha:
        return max(0.1, min(5000.0, float(m_ha.group(1))))
    m_ac = re.search(r"(\d+(?:\.\d+)?)\s*(?:ac|acre|acres)\b", lowered)
    if m_ac:
        return max(0.1, min(5000.0, round(float(m_ac.group(1)) * 0.404686, 2)))
    return max(0.1, float(default_area or 1.0))


def _find_mentioned_crop(text: str, class_labels: list[str]) -> str | None:
    lowered = text.lower()
    for alias, canonical in CROP_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            return canonical
    for crop in class_labels:
        if re.search(rf"\b{re.escape(crop)}\b", lowered):
            return crop
    return None


def _resolve_active_context(
    context_features: dict[str, Any] | None,
    user,
) -> tuple[dict[str, float], str]:
    if context_features:
        cleaned, errs = validate_features(context_features)
        if cleaned and not errs:
            return cleaned, "Active Studio Sensors"

    if user and getattr(user, "is_authenticated", False):
        latest = PredictionRecord.objects.filter(user=user).first()
        if latest:
            return latest.as_features_dict(), f"Latest Saved Plot ({latest.field_name or f'Plot #{latest.pk}'})"

    defaults = {f["key"]: f["default"] for f in FEATURE_META}
    return defaults, "Reference Alluvial Profile"


def answer_copilot_query(
    message: str,
    context_features: dict[str, Any] | None = None,
    user=None,
    model_name: str | None = None,
    area_ha: float = 1.0,
) -> dict[str, Any]:
    """Route a natural-language agronomy query through live ML, counterfactual & telemetry engines."""
    bundle = get_bundle()
    text = (message or "").strip()
    lowered = text.lower()

    active_features, context_source = _resolve_active_context(context_features, user)
    effective_area = _extract_area_ha(text, area_ha)

    inline_feats, inline_hits = _extract_inline_features(text, active_features)
    if inline_feats is not None:
        active_features = inline_feats
        context_source = f"Parsed {inline_hits} Sensor Overrides"

    intel = predict_with_intelligence(active_features, model_name=model_name, area_ha=effective_area)
    crop_info = intel["crop_info"]
    farm = intel["farm_plan"]
    tele = intel["telemetry"]
    anom = intel["anomaly"]
    rot = intel["rotation"]

    mentioned_crop = _find_mentioned_crop(text, bundle["class_labels"])
    wants_switch = any(
        kw in lowered
        for kw in ("switch", "grow ", "convert", "adjust", "change", "reach", "target", "how to", "counterfactual", "instead", "turn")
    )

    # 0. Direct inline sensor simulation (when user supplies new sensor parameters without a specific sub-intent)
    has_specific_subintent = (
        mentioned_crop is not None
        or any(kw in lowered for kw in ("fertilizer", "urea", "dap", "mop", "bag", "yield", "harvest", "rotation", "next season", "anomaly", "vpd", "stress", "lock"))
    )
    if inline_feats is not None and not has_specific_subintent:
        top_alt = intel["top_k"][1] if len(intel["top_k"]) > 1 else None
        summary_bullets = [
            f"Top Alternative: {top_alt['emoji']} {top_alt['display_name']} ({top_alt['confidence_pct']}%)" if top_alt else "Dominant classification match.",
            f"Microclimate VPD: {tele['vpd_kpa']} kPa ({tele['vpd_status']}) • Sensor Check: {anom['status']}.",
            f"Primary Action: {intel['prescriptions'][0]['title']}",
        ]
        return {
            "intent": "full_briefing",
            "context_source": context_source,
            "reply": (
                f"Simulated **{context_source}** — optimal crop is **{crop_info['emoji']} {crop_info['display_name']}** "
                f"with **{intel['confidence_pct']}%** confidence, **{intel['consensus']['count']}/{intel['consensus']['total']}** model consensus, "
                f"and Soil Health Score **{intel['soil_health_score']}/100 (Grade {intel['soil_grade']})**."
            ),
            "cards": [
                {
                    "title": f"{crop_info['emoji']} {crop_info['display_name']} Telemetry",
                    "badge": f"Grade {intel['soil_grade']}",
                    "image_url": crop_info["image_url"],
                    "metrics": [
                        {"label": "Confidence", "value": f"{intel['confidence_pct']}%"},
                        {"label": "Soil Health", "value": f"{intel['soil_health_score']}/100"},
                        {"label": "Est. Yield", "value": f"{farm['yield_t_ha']} t/ha"},
                    ],
                    "bars": [
                        {"label": item["display_name"], "pct": item["confidence_pct"]}
                        for item in intel["top_k"][:3]
                    ],
                    "bullets": summary_bullets,
                }
            ],
            "apply_features": active_features,
            "apply_label": f"Load Simulated {crop_info['display_name']} in Studio",
            "quick_replies": [
                "How many fertilizer bags for 3 ha?",
                "How can I switch to Cotton?",
                "Check VPD & anomaly status",
                "Suggest next-season rotation",
            ],
        }

    # 1. Counterfactual Target-Crop Optimization
    if mentioned_crop and (wants_switch or mentioned_crop != intel["predicted_crop"]):
        cf = optimize_counterfactual(active_features, mentioned_crop, model_name=model_name)
        delta_lines = [
            f"{d['label']}: {d['from_val']} -> {d['to_val']} {d['unit']} ({'+' if d['delta'] > 0 else ''}{d['delta']})"
            for d in cf["deltas"]
        ]
        if cf["feasibility"] == "Already Optimal":
            reply = (
                f"Your {context_source} already fits **{cf['target_display']}** at **{cf['before_prob_pct']}%** probability — "
                f"no major nutrient shift is required."
            )
        else:
            reply = (
                f"Counterfactual AI simulated switching from **{crop_info['display_name']}** to "
                f"**{cf['target_display']}** ({cf['feasibility']}). "
                f"Target probability moves from **{cf['before_prob_pct']}% → {cf['after_prob_pct']}%**."
            )
        return {
            "intent": "counterfactual",
            "context_source": context_source,
            "reply": reply,
            "cards": [
                {
                    "title": f"Counterfactual Path → {cf['target_emoji']} {cf['target_display']}",
                    "badge": cf["feasibility"],
                    "image_url": cf["target_image_url"],
                    "metrics": [
                        {"label": "Before Prob", "value": f"{cf['before_prob_pct']}%"},
                        {"label": "After Prob", "value": f"{cf['after_prob_pct']}%"},
                        {"label": "Gain", "value": f"+{cf['probability_gain']}%"},
                    ],
                    "bars": [
                        {"label": "Current Match", "pct": cf["before_prob_pct"]},
                        {"label": f"After Shift ({cf['target_display']})", "pct": cf["after_prob_pct"]},
                    ],
                    "bullets": delta_lines or ["Current soil parameters are already inside the target band."],
                }
            ],
            "apply_features": cf["proposed_features"],
            "apply_label": f"Load {cf['target_display']} Target in Studio",
            "quick_replies": [
                f"Analyze {cf['target_display']} fertilizer bags",
                "Check soil anomaly & VPD",
                "Suggest next-season rotation",
            ],
        }

    # 2. Fertilizer Bags, Yield & Farm Economics
    if any(kw in lowered for kw in ("fertilizer", "urea", "dap", "mop", "bag", "yield", "harvest", "hectare", "acre", "prescription", "nutrient")):
        bags = farm["bags"]
        rx_bullets = [f"{rx['title']} — {rx['detail']}" for rx in intel["prescriptions"][:3]]
        return {
            "intent": "farm_economics",
            "context_source": context_source,
            "reply": (
                f"For **{farm['area_ha']} ha** ({farm['area_acres']} ac) planted with **{crop_info['display_name']}** "
                f"at Soil Health **{intel['soil_health_score']}/100**, projected yield is **{farm['yield_t_ha']} t/ha** "
                f"(**{farm['total_harvest_tons']} metric tons** total)."
            ),
            "cards": [
                {
                    "title": f"{crop_info['emoji']} Farm Input & Yield Plan ({farm['area_ha']} ha)",
                    "badge": f"Est. {farm['total_harvest_tons']} t",
                    "image_url": crop_info["image_url"],
                    "metrics": [
                        {"label": "Urea (46-0-0)", "value": f"{bags['urea_bags']} bags ({bags['urea_kg']} kg)"},
                        {"label": "DAP (18-46-0)", "value": f"{bags['dap_bags']} bags ({bags['dap_kg']} kg)"},
                        {"label": "MOP (0-0-60)", "value": f"{bags['mop_bags']} bags ({bags['mop_kg']} kg)"},
                    ],
                    "bullets": rx_bullets,
                }
            ],
            "quick_replies": [
                "Suggest next-season crop rotation",
                "Check VPD & pH bioavailability",
                "How do I switch to Cotton?",
            ],
        }

    # 3. Anomaly Detection, VPD & Soil Chemistry
    if any(kw in lowered for kw in ("anomaly", "realistic", "ood", "vpd", "climate", "stress", "acidic", "alkaline", "lock", "bioavail")) or re.search(r"\bph\b", lowered):
        bio = tele["bioavailability"]
        bullets = [
            f"IsolationForest & Centroid Check: {anom['message']}",
            f"Vapor Pressure Deficit: {tele['vpd_kpa']} kPa ({tele['vpd_status']}).",
            f"Soil pH Regime ({active_features['ph']}): {tele['ph_regime']} — {tele['ph_note']}",
            f"Availability — N: {bio['N']}, P: {bio['P']}, K: {bio['K']}, Micronutrients: {bio['Micro']}.",
        ]
        if anom["out_of_bounds"]:
            bullets.append("Out-of-bounds alerts: " + "; ".join(anom["out_of_bounds"]))
        return {
            "intent": "telemetry_anomaly",
            "context_source": context_source,
            "reply": (
                f"Sensor Realism Score is **{anom['realism_score']}/100** (**{anom['status']}**, "
                f"nearest crop envelope: {anom['nearest_centroid_crop']} at {anom['nearest_rms_z']}σ). "
                f"Microclimate VPD is **{tele['vpd_kpa']} kPa**."
            ),
            "cards": [
                {
                    "title": "Microclimate VPD & OOD Telemetry",
                    "badge": anom["status"],
                    "metrics": [
                        {"label": "Realism Score", "value": f"{anom['realism_score']}/100"},
                        {"label": "VPD", "value": f"{tele['vpd_kpa']} kPa"},
                        {"label": "pH Bioavail", "value": tele["ph_regime"]},
                    ],
                    "bullets": bullets,
                }
            ],
            "quick_replies": [
                "How many fertilizer bags do I need?",
                "Suggest next-season rotation",
                "Explain 8-model consensus",
            ],
        }

    # 4. Crop Rotation & Nitrogen Credits
    if any(kw in lowered for kw in ("rotation", "next season", "after", "follow", "legume", "nitrogen fix", "cover crop")):
        partner_bullets = [
            f"{p['emoji']} {p['display_name']} ({p['role']}) — Climate fit {p['climate_fit_pct']}%, Sow: {p['sowing']}, N-Credit: +{p['n_credit_kg_ha']} kg/ha"
            for p in rot["partners"]
        ]
        return {
            "intent": "rotation",
            "context_source": context_source,
            "reply": (
                f"Following **{crop_info['display_name']}** ({rot['current_role']}), rotating into a complementary "
                f"partner restores soil nitrogen and disrupts pest cycles:"
            ),
            "cards": [
                {
                    "title": "Next-Season Rotation Recommendations",
                    "badge": rot["current_role"],
                    "image_url": rot["partners"][0]["image_url"] if rot["partners"] else crop_info["image_url"],
                    "metrics": [
                        {"label": "Top Partner", "value": rot["partners"][0]["display_name"] if rot["partners"] else "Chickpea"},
                        {"label": "Climate Fit", "value": f"{rot['partners'][0]['climate_fit_pct']}%" if rot["partners"] else "—"},
                        {"label": "N Credit", "value": f"+{rot['partners'][0]['n_credit_kg_ha']} kg/ha" if rot["partners"] else "0"},
                    ],
                    "bars": [
                        {"label": p["display_name"], "pct": p["climate_fit_pct"]}
                        for p in rot["partners"][:3]
                    ],
                    "bullets": partner_bullets,
                }
            ],
            "quick_replies": [
                "How do I switch to Rice?",
                "Analyze my current soil & weather",
                "Check fertilizer requirements",
            ],
        }

    # 5. Model Consensus, Feature Importance & Benchmarks
    if any(kw in lowered for kw in ("model", "consensus", "accuracy", "random forest", "lightgbm", "benchmark", "feature", "why")):
        top_feats = [f"{fi['feature']} ({round(fi['permutation_importance'] * 100, 1)}% perm)" for fi in bundle["feature_importances"][:4]]
        champ_m = bundle["metrics"][bundle["champion_name"]]
        return {
            "intent": "model_explain",
            "context_source": context_source,
            "reply": (
                f"**{intel['consensus']['count']} of {intel['consensus']['total']}** ML pipelines agree on "
                f"**{crop_info['display_name']}** ({intel['confidence_pct']}% confidence). "
                f"Champion **{bundle['champion_name']}** holds **{round(champ_m['cv_mean']*100, 2)}%** 5-fold CV accuracy."
            ),
            "cards": [
                {
                    "title": "8-Pipeline Consensus & XAI Drivers",
                    "badge": f"{intel['consensus']['pct']}% Agreement",
                    "metrics": [
                        {"label": "Champion", "value": bundle["champion_name"]},
                        {"label": "5-Fold CV", "value": f"{round(champ_m['cv_mean']*100, 2)}%"},
                        {"label": "Top Alt", "value": intel["top_k"][1]["display_name"] if len(intel["top_k"]) > 1 else "—"},
                    ],
                    "bullets": [
                        "Top permutation drivers: " + ", ".join(top_feats),
                        f"Runner-up candidate: {intel['top_k'][1]['display_name']} ({intel['top_k'][1]['confidence_pct']}%)" if len(intel["top_k"]) > 1 else "Single dominant class.",
                    ],
                }
            ],
            "quick_replies": [
                "How many fertilizer bags do I need?",
                "Check soil anomaly & VPD",
                "How do I switch to Maize?",
            ],
        }

    # 6. Default: Comprehensive Active Plot Briefing
    top_alt = intel["top_k"][1] if len(intel["top_k"]) > 1 else None
    summary_bullets = [
        f"Top Alternative: {top_alt['emoji']} {top_alt['display_name']} ({top_alt['confidence_pct']}%)" if top_alt else "Dominant classification match.",
        f"Microclimate VPD: {tele['vpd_kpa']} kPa ({tele['vpd_status']}) • Sensor Check: {anom['status']}.",
        f"Primary Action: {intel['prescriptions'][0]['title']}",
    ]
    return {
        "intent": "full_briefing",
        "context_source": context_source,
        "reply": (
            f"Based on **{context_source}**, the optimal crop is **{crop_info['emoji']} {crop_info['display_name']}** "
            f"with **{intel['confidence_pct']}%** confidence, **{intel['consensus']['count']}/{intel['consensus']['total']}** model consensus, "
            f"and Soil Health Score **{intel['soil_health_score']}/100 (Grade {intel['soil_grade']})**."
        ),
        "cards": [
            {
                "title": f"{crop_info['emoji']} {crop_info['display_name']} Telemetry",
                "badge": f"Grade {intel['soil_grade']}",
                "image_url": crop_info["image_url"],
                "metrics": [
                    {"label": "Confidence", "value": f"{intel['confidence_pct']}%"},
                    {"label": "Soil Health", "value": f"{intel['soil_health_score']}/100"},
                    {"label": "Est. Yield", "value": f"{farm['yield_t_ha']} t/ha"},
                ],
                "bars": [
                    {"label": item["display_name"], "pct": item["confidence_pct"]}
                    for item in intel["top_k"][:3]
                ],
                "bullets": summary_bullets,
            }
        ],
        "quick_replies": [
            "How many fertilizer bags for 3 ha?",
            "How can I switch to Cotton?",
            "Check VPD & anomaly status",
            "Suggest next-season rotation",
        ],
    }
