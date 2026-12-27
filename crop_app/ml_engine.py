"""Thread-safe ML inference, multi-model consensus, and XAI agronomic engine."""

from __future__ import annotations

import math
import os
import pickle
import threading
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
import sklearn
from django.conf import settings
from sklearn.ensemble import IsolationForest

from .agronomy_data import (
    CROP_AGRONOMY_BENCHMARKS,
    CROP_METADATA,
    FEATURE_KEYS,
    FEATURE_META,
    SOIL_PRESETS,
    get_crop_image_url,
)
from .ml_model import FEATURE_COLUMNS, train_and_save_all

_BUNDLE_LOCK = threading.Lock()
_CACHED_BUNDLE: dict[str, Any] | None = None
_CACHED_ISOF: IsolationForest | None = None

INPUT_BOUNDS = {
    "N": (0.0, 300.0),
    "P": (0.0, 300.0),
    "K": (0.0, 400.0),
    "temperature": (-10.0, 60.0),
    "humidity": (0.0, 100.0),
    "ph": (0.0, 14.0),
    "rainfall": (0.0, 1000.0),
}


def _bundle_path() -> Path:
    return Path(settings.BASE_DIR) / "artifacts" / "ml_bundle.pkl"


def get_bundle(force_reload: bool = False) -> dict[str, Any]:
    """Load and cache the trained ML bundle, auto-training if absent or version-incompatible."""
    global _CACHED_BUNDLE
    with _BUNDLE_LOCK:
        if _CACHED_BUNDLE is not None and not force_reload:
            return _CACHED_BUNDLE

        path = _bundle_path()
        if path.exists():
            try:
                with open(path, "rb") as fh:
                    loaded = pickle.load(fh)
                saved_sk = loaded.get("sklearn_version")
                if saved_sk and saved_sk != sklearn.__version__:
                    raise ValueError(f"sklearn version mismatch: {saved_sk} != {sklearn.__version__}")
                # Verify unpickled models actually execute predict cleanly
                champ = loaded["models"][loaded["champion_name"]]
                probe_df = pd.DataFrame([[90.0, 42.0, 43.0, 22.0, 82.0, 6.5, 210.0]], columns=FEATURE_COLUMNS)
                champ.predict(probe_df)
                _CACHED_BUNDLE = loaded
                return _CACHED_BUNDLE
            except Exception:
                pass

        _CACHED_BUNDLE = train_and_save_all(settings.BASE_DIR)
        return _CACHED_BUNDLE


def retrain_models() -> dict[str, Any]:
    """Trigger fresh model training & cross-validation and refresh the cache."""
    global _CACHED_BUNDLE
    with _BUNDLE_LOCK:
        _CACHED_BUNDLE = train_and_save_all(settings.BASE_DIR)
        return _CACHED_BUNDLE


def validate_features(raw: dict[str, Any]) -> tuple[dict[str, float] | None, list[str]]:
    """Parse and validate all 7 agronomic inputs."""
    cleaned: dict[str, float] = {}
    errors: list[str] = []

    for meta in FEATURE_META:
        key = meta["key"]
        raw_val = raw.get(key)
        if raw_val is None or str(raw_val).strip() == "":
            errors.append(f"{meta['label']} is required.")
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"{meta['label']} must be a valid number.")
            continue

        if not math.isfinite(val):
            errors.append(f"{meta['label']} must be finite.")
            continue

        low, high = INPUT_BOUNDS[key]
        if val < low or val > high:
            errors.append(f"{meta['label']} must be between {low:g} and {high:g} {meta['unit']}.")
            continue

        cleaned[key] = round(val, 4)

    if errors:
        return None, errors
    return cleaned, []


def _normalize_for_radar(key: str, val: float, global_stats: dict) -> float:
    gs = global_stats[key]
    span = max(gs["max"] - gs["min"], 1e-6)
    norm = ((val - gs["min"]) / span) * 100.0
    return round(float(max(4.0, min(100.0, norm))), 1)


def _compute_feature_alignment(key: str, val: float, stats: dict) -> tuple[float, str, float]:
    """Return (alignment_0_100, status_label, z_score) relative to crop distribution."""
    mean = stats["mean"]
    std = max(stats["std"], 1e-3)
    p25 = stats["p25"]
    p75 = stats["p75"]
    z = (val - mean) / std

    if p25 <= val <= p75:
        alignment = 100.0 - min(12.0, abs(z) * 8.0)
        status = "Optimal"
    elif val < p25:
        dist = abs(z)
        alignment = max(8.0, 92.0 * math.exp(-0.28 * max(0.0, dist - 0.6) ** 2))
        status = "Deficit" if dist > 1.8 else "Slightly Low"
    else:
        dist = abs(z)
        alignment = max(8.0, 92.0 * math.exp(-0.28 * max(0.0, dist - 0.6) ** 2))
        status = "Excess" if dist > 1.8 else "Slightly High"

    return round(float(alignment), 1), status, round(float(z), 2)


def _soil_grade(score: float) -> tuple[str, str]:
    if score >= 88:
        return "A+", "Peak Agronomic Fit"
    if score >= 76:
        return "A", "Strong Suitability"
    if score >= 62:
        return "B", "Manageable With Amendments"
    if score >= 45:
        return "C", "Moderate Stress Risk"
    return "D", "High Intervention Required"


def _build_prescriptions(
    crop_key: str,
    features: dict[str, float],
    crop_stats: dict[str, dict],
) -> list[dict[str, str]]:
    """Generate concrete soil-amendment & irrigation actions from NPK/pH/climate gaps."""
    actions: list[dict[str, str]] = []
    meta = CROP_METADATA.get(crop_key, {})
    is_legume = "Pulse" in meta.get("category", "")

    n_val, p_val, k_val = features["N"], features["P"], features["K"]
    ph_val, rain_val = features["ph"], features["rainfall"]

    n_stat = crop_stats["N"]
    p_stat = crop_stats["P"]
    k_stat = crop_stats["K"]
    ph_stat = crop_stats["ph"]
    rain_stat = crop_stats["rainfall"]

    # Nitrogen advisory
    if n_val < n_stat["p25"]:
        gap = round(max(5.0, n_stat["mean"] - n_val), 1)
        if is_legume:
            actions.append({
                "parameter": "Nitrogen (N)",
                "severity": "info",
                "title": f"Rhizobium Seed Inoculation (+{gap} kg/ha target)",
                "detail": (
                    f"{meta.get('display_name', crop_key.title())} fixes atmospheric nitrogen. "
                    f"Apply a light starter N dose (~{round(gap * 0.4, 1)} kg/ha) plus Rhizobium bio-inoculant."
                ),
            })
        else:
            urea_kg = round(gap / 0.46, 1)
            actions.append({
                "parameter": "Nitrogen (N)",
                "severity": "warn" if n_val < n_stat["p10"] else "info",
                "title": f"Supplement Nitrogen by ~{gap} kg/ha",
                "detail": f"Target ~{urea_kg} kg/ha Urea (46-0-0) split across basal and vegetative top-dressing.",
            })
    elif n_val > n_stat["p90"] + 15:
        actions.append({
            "parameter": "Nitrogen (N)",
            "severity": "warn",
            "title": "Curb Excess Basal Nitrogen",
            "detail": f"Soil N ({n_val:g} kg/ha) exceeds 90th percentile ({n_stat['p90']:g}). Omit basal Urea to prevent lodging.",
        })

    # Phosphorus advisory
    if p_val < p_stat["p25"]:
        gap = round(max(5.0, p_stat["mean"] - p_val), 1)
        dap_kg = round(gap / 0.46, 1)
        actions.append({
            "parameter": "Phosphorus (P)",
            "severity": "warn" if p_val < p_stat["p10"] else "info",
            "title": f"Boost Root-Zone Phosphorus (+{gap} kg/ha)",
            "detail": f"Band-place ~{dap_kg} kg/ha DAP (18-46-0) or SSP near root depth before sowing.",
        })

    # Potassium advisory
    if k_val < k_stat["p25"]:
        gap = round(max(5.0, k_stat["mean"] - k_val), 1)
        mop_kg = round(gap / 0.60, 1)
        actions.append({
            "parameter": "Potassium (K)",
            "severity": "warn" if k_val < k_stat["p10"] else "info",
            "title": f"Replenish Potassium Reserves (+{gap} kg/ha)",
            "detail": f"Incorporate ~{mop_kg} kg/ha Muriate of Potash (0-0-60) to strengthen drought and disease tolerance.",
        })

    # Soil pH buffering
    if ph_val < ph_stat["p10"] or ph_val < 5.4:
        actions.append({
            "parameter": "Soil pH",
            "severity": "danger" if ph_val < 5.0 else "warn",
            "title": f"Raise Acidic Soil pH ({ph_val:.1f} -> {ph_stat['median']:.1f})",
            "detail": "Incorporate agricultural calcitic/dolomitic lime 2–3 weeks before sowing to prevent Al toxicity and P lockup.",
        })
    elif ph_val > ph_stat["p90"] or ph_val > 7.9:
        actions.append({
            "parameter": "Soil pH",
            "severity": "warn",
            "title": f"Buffer Alkaline Soil pH ({ph_val:.1f} -> {ph_stat['median']:.1f})",
            "detail": "Apply agricultural gypsum or elemental sulfur alongside organic compost to unlock Zinc and Iron.",
        })

    # Water / Rainfall advisory
    if rain_val < rain_stat["p25"]:
        deficit_mm = round(rain_stat["mean"] - rain_val, 0)
        actions.append({
            "parameter": "Moisture Balance",
            "severity": "warn" if rain_val < rain_stat["p10"] else "info",
            "title": f"Plan Supplemental Irrigation (~{deficit_mm:g} mm deficit)",
            "detail": "Adopt drip or scheduled critical-stage irrigation and surface straw mulching to cut evaporation.",
        })
    elif rain_val > rain_stat["p90"] and meta.get("water_need") not in ("Very High", "High"):
        actions.append({
            "parameter": "Drainage",
            "severity": "warn",
            "title": "Construct Surface Drainage Furrows",
            "detail": f"Rainfall ({rain_val:g} mm) is above the ideal upper envelope ({rain_stat['p90']:g} mm); prevent root waterlogging.",
        })

    if not actions:
        actions.append({
            "parameter": "Balanced Profile",
            "severity": "success",
            "title": "Field Parameters Sit Inside Optimal Window",
            "detail": meta.get("tips", ["Maintain standard split NPK schedule and routine pest scouting."])[0],
        })

    return actions


def _confidence_tier(prob: float) -> str:
    pct = prob * 100.0
    if pct >= 75:
        return "Primary Match"
    if pct >= 30:
        return "Strong Alternative"
    if pct >= 10:
        return "Viable Option"
    return "Low Probability"


def predict_with_intelligence(
    features: dict[str, float],
    model_name: str | None = None,
    area_ha: float = 1.0,
) -> dict[str, Any]:
    """Run full prediction, top-K probabilities, multi-model consensus, and XAI report."""
    bundle = get_bundle()
    models_map: dict[str, Any] = bundle["models"]
    chosen_name = model_name if model_name in models_map else bundle["champion_name"]
    chosen_model = models_map[chosen_name]

    ordered = [features[col] for col in FEATURE_COLUMNS]
    df_row = pd.DataFrame([ordered], columns=FEATURE_COLUMNS)

    # Primary prediction & probabilities
    if hasattr(chosen_model, "predict_proba"):
        probs = chosen_model.predict_proba(df_row)[0]
        classes = list(chosen_model.classes_)
    else:
        pred_cls = chosen_model.predict(df_row)[0]
        classes = bundle["class_labels"]
        probs = np.array([1.0 if c == pred_cls else 0.0 for c in classes])

    ranked_indices = np.argsort(probs)[::-1]
    top_k = []
    for idx in ranked_indices[:5]:
        crop_key = str(classes[idx])
        prob_val = float(probs[idx])
        c_meta = CROP_METADATA.get(crop_key, {})
        top_k.append({
            "crop": crop_key,
            "display_name": c_meta.get("display_name", crop_key.title()),
            "scientific_name": c_meta.get("scientific_name", ""),
            "category": c_meta.get("category", "Crop"),
            "emoji": c_meta.get("emoji", "🌱"),
            "image_url": get_crop_image_url(crop_key),
            "accent": c_meta.get("accent", "#10b981"),
            "probability": round(prob_val, 4),
            "confidence_pct": round(prob_val * 100.0, 2),
            "tier": _confidence_tier(prob_val),
        })

    primary = top_k[0]
    predicted_crop = primary["crop"]

    # Multi-model consensus across all trained models
    vote_counter: Counter[str] = Counter()
    model_votes: list[dict[str, Any]] = []
    for m_name, m_est in models_map.items():
        m_pred = str(m_est.predict(df_row)[0])
        m_conf = 100.0
        if hasattr(m_est, "predict_proba"):
            m_probs = m_est.predict_proba(df_row)[0]
            m_conf = round(float(np.max(m_probs)) * 100.0, 1)
        vote_counter[m_pred] += 1
        m_meta = CROP_METADATA.get(m_pred, {})
        model_votes.append({
            "model": m_name,
            "family": bundle["metrics"][m_name]["family"],
            "prediction": m_pred,
            "display_name": m_meta.get("display_name", m_pred.title()),
            "emoji": m_meta.get("emoji", "🌱"),
            "confidence_pct": m_conf,
            "agrees_with_primary": m_pred == predicted_crop,
            "cv_accuracy_pct": round(bundle["metrics"][m_name]["cv_mean"] * 100.0, 2),
        })

    consensus_count = int(vote_counter[predicted_crop])
    total_models = len(models_map)
    consensus_pct = round((consensus_count / total_models) * 100.0, 1)

    # Local XAI soil & climate alignment vs empirical crop envelope
    crop_profile = bundle["crop_profiles"][predicted_crop]
    crop_features_stats = crop_profile["features"]
    global_stats = bundle["global_stats"]

    parameter_diagnostics: list[dict[str, Any]] = []
    alignment_scores: list[float] = []
    radar_labels: list[str] = []
    radar_user: list[float] = []
    radar_ideal: list[float] = []

    for meta in FEATURE_META:
        key = meta["key"]
        val = features[key]
        stats = crop_features_stats[key]
        align, status, z = _compute_feature_alignment(key, val, stats)
        alignment_scores.append(align)

        u_norm = _normalize_for_radar(key, val, global_stats)
        i_norm = _normalize_for_radar(key, stats["mean"], global_stats)
        radar_labels.append(meta["short"])
        radar_user.append(u_norm)
        radar_ideal.append(i_norm)

        parameter_diagnostics.append({
            "key": key,
            "label": meta["label"],
            "short": meta["short"],
            "unit": meta["unit"],
            "color": meta["color"],
            "user_value": round(val, 2),
            "ideal_mean": round(stats["mean"], 2),
            "ideal_p25": round(stats["p25"], 2),
            "ideal_p75": round(stats["p75"], 2),
            "ideal_min": round(stats["min"], 2),
            "ideal_max": round(stats["max"], 2),
            "delta": round(val - stats["mean"], 2),
            "z_score": z,
            "alignment_score": align,
            "status": status,
        })

    soil_health_score = round(float(np.mean(alignment_scores)), 1)
    grade, grade_label = _soil_grade(soil_health_score)
    prescriptions = _build_prescriptions(predicted_crop, features, crop_features_stats)
    telemetry = compute_microclimate_telemetry(features)
    anomaly = detect_soil_anomaly(features)
    farm_plan = compute_farm_plan(
        predicted_crop, features, soil_health_score, crop_features_stats, area_ha=area_ha
    )
    rotation = recommend_rotation(predicted_crop, features)

    crop_info = CROP_METADATA.get(predicted_crop, {})
    return {
        "model_used": chosen_name,
        "champion_name": bundle["champion_name"],
        "features": features,
        "predicted_crop": predicted_crop,
        "crop_info": {
            "crop": predicted_crop,
            "display_name": crop_info.get("display_name", predicted_crop.title()),
            "scientific_name": crop_info.get("scientific_name", ""),
            "category": crop_info.get("category", "Crop"),
            "season": crop_info.get("season", "Seasonal"),
            "water_need": crop_info.get("water_need", "Moderate"),
            "cycle_days": crop_info.get("cycle_days", "90–120 days"),
            "soil_type": crop_info.get("soil_type", "Loam"),
            "emoji": crop_info.get("emoji", "🌱"),
            "image_url": get_crop_image_url(predicted_crop),
            "accent": crop_info.get("accent", "#10b981"),
            "summary": crop_info.get("summary", ""),
            "tips": crop_info.get("tips", []),
            "sample_count": crop_profile["count"],
        },
        "confidence_pct": primary["confidence_pct"],
        "top_k": top_k,
        "consensus": {
            "count": consensus_count,
            "total": total_models,
            "pct": consensus_pct,
            "votes": model_votes,
            "vote_breakdown": [
                {
                    "crop": k,
                    "display_name": CROP_METADATA.get(k, {}).get("display_name", k.title()),
                    "count": v,
                }
                for k, v in vote_counter.most_common()
            ],
        },
        "soil_health_score": soil_health_score,
        "soil_grade": grade,
        "soil_grade_label": grade_label,
        "parameter_diagnostics": parameter_diagnostics,
        "prescriptions": prescriptions,
        "telemetry": telemetry,
        "anomaly": anomaly,
        "farm_plan": farm_plan,
        "rotation": rotation,
        "radar": {
            "labels": radar_labels,
            "user": radar_user,
            "ideal": radar_ideal,
        },
    }


def _get_anomaly_detector() -> IsolationForest | None:
    """Lazily fit and cache a scikit-learn IsolationForest on dataset.csv."""
    global _CACHED_ISOF
    with _BUNDLE_LOCK:
        if _CACHED_ISOF is not None:
            return _CACHED_ISOF
        dataset_path = Path(settings.BASE_DIR) / "dataset.csv"
        if not dataset_path.exists():
            return None
        df = pd.read_csv(dataset_path)
        iso = IsolationForest(n_estimators=120, contamination=0.04, random_state=42, n_jobs=1)
        iso.fit(df[FEATURE_COLUMNS])
        _CACHED_ISOF = iso
        return _CACHED_ISOF


def detect_soil_anomaly(features: dict[str, float]) -> dict[str, Any]:
    """Combine IsolationForest OOD check with standardized nearest-crop centroid distance."""
    bundle = get_bundle()
    crop_profiles = bundle["crop_profiles"]
    global_stats = bundle["global_stats"]

    # Nearest standardized distance across all 22 empirical crop envelopes
    best_crop = ""
    best_dist = float("inf")
    for crop_key, prof in crop_profiles.items():
        sq_sum = 0.0
        for col in FEATURE_COLUMNS:
            st = prof["features"][col]
            z = (features[col] - st["mean"]) / max(st["std"], 0.5)
            sq_sum += z * z
        rms_z = math.sqrt(sq_sum / len(FEATURE_COLUMNS))
        if rms_z < best_dist:
            best_dist = rms_z
            best_crop = crop_key

    # Flag parameters outside global empirical dataset bounds
    out_of_bounds = []
    for meta in FEATURE_META:
        col = meta["key"]
        gs = global_stats[col]
        val = features[col]
        if val < gs["min"] or val > gs["max"]:
            out_of_bounds.append(
                f"{meta['short']} ({val:g} outside {gs['min']:g}–{gs['max']:g} {meta['unit']})"
            )

    iso_pred = 1
    iso_score = 0.1
    iso = _get_anomaly_detector()
    if iso is not None:
        df_row = pd.DataFrame([[features[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        iso_pred = int(iso.predict(df_row)[0])
        iso_score = float(iso.decision_function(df_row)[0])

    realism_score = max(5.0, min(99.5, 100.0 * math.exp(-0.22 * max(0.0, best_dist - 0.75) ** 2)))
    if out_of_bounds or (iso_pred == -1 and best_dist > 2.4):
        status = "Out-of-Distribution Anomaly"
        severity = "danger"
        message = (
            "Sensor profile lies outside the historical 2,200-sample manifold; "
            "predictions represent model extrapolation."
        )
    elif iso_pred == -1 or best_dist > 1.7:
        status = "Boundary Regime"
        severity = "warn"
        message = (
            f"Unusual combination of soil/climate readings (closest empirical envelope: "
            f"{CROP_METADATA.get(best_crop, {}).get('display_name', best_crop.title())})."
        )
    else:
        status = "In-Distribution"
        severity = "success"
        message = "Readings fall cleanly inside observed agricultural sensor distributions."

    return {
        "status": status,
        "severity": severity,
        "realism_score": round(realism_score, 1),
        "nearest_centroid_crop": CROP_METADATA.get(best_crop, {}).get("display_name", best_crop.title()),
        "nearest_rms_z": round(best_dist, 2),
        "isolation_flag": iso_pred == -1,
        "isolation_margin": round(iso_score, 3),
        "out_of_bounds": out_of_bounds,
        "message": message,
    }


def compute_microclimate_telemetry(features: dict[str, float]) -> dict[str, Any]:
    """Compute realistic biometeorological VPD (Tetens formula) & pH bioavailability."""
    temp = features["temperature"]
    rh = features["humidity"]
    ph = features["ph"]

    # Tetens saturation vapor pressure (kPa) & Vapor Pressure Deficit (kPa)
    sat_vp = 0.6108 * math.exp((17.27 * temp) / (temp + 237.3))
    vpd = max(0.0, sat_vp * (1.0 - (rh / 100.0)))

    if vpd < 0.4:
        vpd_status = "Low Transpiration / Fungal Risk"
        vpd_tone = "warn"
    elif vpd <= 1.25:
        vpd_status = "Optimal Stomatal Window"
        vpd_tone = "success"
    elif vpd <= 1.8:
        vpd_status = "Active Evapotranspiration"
        vpd_tone = "info"
    else:
        vpd_status = "High Vapor Stress"
        vpd_tone = "danger"

    # Soil pH chemistry & nutrient availability
    if ph < 5.5:
        ph_regime = "Strongly Acidic"
        ph_note = "Elevated Al/Mn solubility; Phosphorus fixation risk. Lime amendment advised."
        bioavail = {"N": "Moderate", "P": "Low (Fixed)", "K": "Low", "Micro": "High (Fe/Mn)"}
    elif ph <= 7.3:
        ph_regime = "Optimal Bioavailable Window"
        ph_note = "Peak microbial nitrification and balanced macro/micronutrient solubility."
        bioavail = {"N": "Optimal", "P": "Optimal", "K": "Optimal", "Micro": "Optimal"}
    else:
        ph_regime = "Alkaline / Calcareous"
        ph_note = "Risk of Iron, Zinc, and Phosphorus lockup into insoluble Calcium phosphates."
        bioavail = {"N": "Moderate", "P": "Low (Ca-Lock)", "K": "High", "Micro": "Low (Fe/Zn)"}

    return {
        "vpd_kpa": round(vpd, 2),
        "sat_vp_kpa": round(sat_vp, 2),
        "vpd_status": vpd_status,
        "vpd_tone": vpd_tone,
        "ph_regime": ph_regime,
        "ph_note": ph_note,
        "bioavailability": bioavail,
    }


def compute_farm_plan(
    crop_key: str,
    features: dict[str, float],
    soil_health_score: float,
    crop_stats: dict[str, dict],
    area_ha: float = 1.0,
) -> dict[str, Any]:
    """Scale agronomic yield projection, irrigation water & 50-kg fertilizer bags by acreage."""
    safe_area = max(0.1, min(10000.0, float(area_ha or 1.0)))
    bench = CROP_AGRONOMY_BENCHMARKS.get(
        crop_key, {"yield_min": 2.0, "yield_max": 4.0, "water_mm": 600, "sowing": "Seasonal", "harvest": "Seasonal"}
    )

    # Scale expected yield within benchmark envelope using Soil Health Score (0-100)
    health_ratio = max(0.25, min(1.0, soil_health_score / 100.0))
    est_yield_per_ha = bench["yield_min"] + (bench["yield_max"] - bench["yield_min"]) * (0.35 + 0.65 * health_ratio)
    total_harvest_tons = est_yield_per_ha * safe_area

    # Fertilizer gap calculation in kg/ha and 50 kg commercial bags
    n_gap_ha = max(0.0, crop_stats["N"]["mean"] - features["N"]) if features["N"] < crop_stats["N"]["p25"] else 0.0
    p_gap_ha = max(0.0, crop_stats["P"]["mean"] - features["P"]) if features["P"] < crop_stats["P"]["p25"] else 0.0
    k_gap_ha = max(0.0, crop_stats["K"]["mean"] - features["K"]) if features["K"] < crop_stats["K"]["p25"] else 0.0

    urea_kg = round((n_gap_ha / 0.46) * safe_area, 1)
    dap_kg = round((p_gap_ha / 0.46) * safe_area, 1)
    mop_kg = round((k_gap_ha / 0.60) * safe_area, 1)

    irrigation_deficit_mm = max(0.0, round(bench["water_mm"] - features["rainfall"], 0))
    irrigation_m3_total = round(irrigation_deficit_mm * 10.0 * safe_area, 0)

    return {
        "area_ha": round(safe_area, 2),
        "area_acres": round(safe_area * 2.47105, 2),
        "yield_t_ha": round(est_yield_per_ha, 2),
        "yield_range": f"{bench['yield_min']}–{bench['yield_max']} t/ha",
        "total_harvest_tons": round(total_harvest_tons, 2),
        "sowing_window": bench["sowing"],
        "harvest_window": bench["harvest"],
        "season_water_mm": bench["water_mm"],
        "irrigation_deficit_mm": int(irrigation_deficit_mm),
        "irrigation_m3_total": int(irrigation_m3_total),
        "bags": {
            "urea_kg": urea_kg,
            "urea_bags": int(math.ceil(urea_kg / 50.0)) if urea_kg > 0 else 0,
            "dap_kg": dap_kg,
            "dap_bags": int(math.ceil(dap_kg / 50.0)) if dap_kg > 0 else 0,
            "mop_kg": mop_kg,
            "mop_bags": int(math.ceil(mop_kg / 50.0)) if mop_kg > 0 else 0,
        },
    }


def recommend_rotation(crop_key: str, features: dict[str, float]) -> dict[str, Any]:
    """Recommend next-season rotation crops based on soil N recovery and climate fit."""
    bundle = get_bundle()
    crop_profiles = bundle["crop_profiles"]
    bench = CROP_AGRONOMY_BENCHMARKS.get(crop_key, {})
    candidate_keys = bench.get("next", ["mungbean", "chickpea", "lentil"])

    partners = []
    for cand in candidate_keys:
        if cand not in crop_profiles:
            continue
        prof = crop_profiles[cand]["features"]
        temp_fit, _, _ = _compute_feature_alignment("temperature", features["temperature"], prof["temperature"])
        ph_fit, _, _ = _compute_feature_alignment("ph", features["ph"], prof["ph"])
        climate_fit = round((temp_fit * 0.6 + ph_fit * 0.4), 1)
        c_meta = CROP_METADATA.get(cand, {})
        c_bench = CROP_AGRONOMY_BENCHMARKS.get(cand, {})
        partners.append({
            "crop": cand,
            "display_name": c_meta.get("display_name", cand.title()),
            "emoji": c_meta.get("emoji", "🌱"),
            "image_url": get_crop_image_url(cand),
            "role": c_bench.get("role", "Rotation Partner"),
            "n_credit_kg_ha": c_bench.get("n_credit", 0),
            "sowing": c_bench.get("sowing", "Next Season"),
            "climate_fit_pct": climate_fit,
        })

    partners.sort(key=lambda p: p["climate_fit_pct"], reverse=True)
    return {
        "current_role": bench.get("role", "Primary Crop"),
        "current_n_credit": bench.get("n_credit", 0),
        "partners": partners,
    }


def optimize_counterfactual(
    features: dict[str, float],
    target_crop: str,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Compute minimum soil/irrigation shift required to flip/optimize for target_crop."""
    bundle = get_bundle()
    target_key = target_crop.strip().lower()
    if target_key not in bundle["crop_profiles"]:
        raise ValueError(f"Unknown target crop '{target_crop}'.")

    models_map = bundle["models"]
    chosen_name = model_name if model_name in models_map else bundle["champion_name"]
    chosen_model = models_map[chosen_name]
    classes = list(getattr(chosen_model, "classes_", bundle["class_labels"]))
    target_idx = classes.index(target_key)

    def _prob_for(feat_dict: dict[str, float]) -> tuple[str, float]:
        df_row = pd.DataFrame([[feat_dict[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        if hasattr(chosen_model, "predict_proba"):
            probs = chosen_model.predict_proba(df_row)[0]
            top_i = int(np.argmax(probs))
            return str(classes[top_i]), round(float(probs[target_idx]) * 100.0, 2)
        pred = str(chosen_model.predict(df_row)[0])
        return pred, (100.0 if pred == target_key else 0.0)

    before_pred, before_prob = _prob_for(features)
    target_stats = bundle["crop_profiles"][target_key]["features"]

    # Step 1: Adjust only actionable soil & water knobs (N, P, K, ph, rainfall) incrementally
    candidate = dict(features)
    manageable_knobs = ["N", "P", "K", "ph", "rainfall"]

    for alpha in [0.25, 0.5, 0.75, 1.0]:
        trial = dict(features)
        for k in manageable_knobs:
            st = target_stats[k]
            # Clamping toward [p25, p75] minimum bound first to minimize effort
            goal = st["p25"] if features[k] < st["p25"] else (st["p75"] if features[k] > st["p75"] else features[k])
            if alpha == 1.0:
                goal = st["mean"]
            trial[k] = round(features[k] + alpha * (goal - features[k]), 2 if k == "ph" else 1)
        pred_lbl, prob_val = _prob_for(trial)
        candidate = trial
        if pred_lbl == target_key and prob_val >= 65.0:
            break

    after_pred, after_prob = _prob_for(candidate)

    # Check if climate (temperature/humidity) is a hard barrier preventing soil-only switch
    climate_gap = False
    if after_pred != target_key or after_prob < 50.0:
        climate_trial = dict(candidate)
        for ck in ["temperature", "humidity"]:
            climate_trial[ck] = round(target_stats[ck]["mean"], 1)
        c_pred, c_prob = _prob_for(climate_trial)
        if c_prob > after_prob + 10.0:
            climate_gap = True
            candidate = climate_trial
            after_pred, after_prob = c_pred, c_prob

    deltas = []
    for meta in FEATURE_META:
        k = meta["key"]
        diff = round(candidate[k] - features[k], 2 if k == "ph" else 1)
        if abs(diff) >= (0.15 if k == "ph" else 1.0):
            deltas.append({
                "key": k,
                "label": meta["short"],
                "unit": meta["unit"],
                "from_val": round(features[k], 2 if k == "ph" else 1),
                "to_val": candidate[k],
                "delta": diff,
                "actionable": k in manageable_knobs,
            })

    t_meta = CROP_METADATA.get(target_key, {})
    if before_pred == target_key and before_prob >= 75.0:
        feasibility = "Already Optimal"
    elif not climate_gap and after_pred == target_key:
        feasibility = "High (Soil & Water Amendment)"
    elif climate_gap and after_pred == target_key:
        feasibility = "Climate-Constrained (Needs Microclimate/Season Shift)"
    else:
        feasibility = "Moderate (Partial Suitability)"

    return {
        "target_crop": target_key,
        "target_display": t_meta.get("display_name", target_key.title()),
        "target_emoji": t_meta.get("emoji", "🌱"),
        "target_image_url": get_crop_image_url(target_key),
        "model_used": chosen_name,
        "before_crop": before_pred,
        "before_prob_pct": before_prob,
        "after_crop": after_pred,
        "after_prob_pct": after_prob,
        "probability_gain": round(after_prob - before_prob, 2),
        "feasibility": feasibility,
        "climate_constrained": climate_gap,
        "proposed_features": candidate,
        "deltas": deltas,
    }


def predict_batch_dataframe(
    df: pd.DataFrame,
    model_name: str | None = None,
    max_rows: int = 2000,
) -> dict[str, Any]:
    """Run vectorized predictions and agronomic scoring across an uploaded CSV DataFrame."""
    bundle = get_bundle()
    models_map = bundle["models"]
    chosen_name = model_name if model_name in models_map else bundle["champion_name"]
    chosen_model = models_map[chosen_name]

    # Case-insensitive & neat-header column normalization
    col_aliases = {
        "N": ["n", "nitrogen", "nitrogen (kg/ha)"],
        "P": ["p", "phosphorus", "phosphorus (kg/ha)"],
        "K": ["k", "potassium", "potassium (kg/ha)"],
        "temperature": ["temperature", "temp", "temperature (c)", "temperature (°c)", "temp (c)"],
        "humidity": ["humidity", "humid", "humidity (%)", "relative humidity"],
        "ph": ["ph", "soil ph", "soil_ph"],
        "rainfall": ["rainfall", "rain", "rainfall (mm)", "seasonal rainfall (mm)"],
    }
    col_lookup = {col.strip().lower(): col for col in df.columns}
    rename_map: dict[str, str] = {}
    missing: list[str] = []
    for req in FEATURE_COLUMNS:
        match = None
        for alias in col_aliases.get(req, [req.lower()]):
            if alias in col_lookup:
                match = col_lookup[alias]
                break
        if match is None:
            missing.append(req)
        else:
            rename_map[match] = req

    if missing:
        raise ValueError(
            f"Missing required CSV column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(FEATURE_COLUMNS)}."
        )

    work_df = df.copy().rename(columns=rename_map)
    if len(work_df) == 0:
        raise ValueError("Uploaded CSV contains zero data rows.")
    if len(work_df) > max_rows:
        work_df = work_df.iloc[:max_rows].copy()

    plot_col = (
        col_lookup.get("plot_id")
        or col_lookup.get("plot id")
        or col_lookup.get("field_name")
        or col_lookup.get("field / plot name")
        or col_lookup.get("plot")
    )
    plot_names = (
        work_df[plot_col].astype(str).str.strip().tolist()
        if plot_col
        else [f"Plot-{i + 1:03d}" for i in range(len(work_df))]
    )

    X_batch = work_df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    bad_mask = X_batch.isna().any(axis=1)
    if bad_mask.any():
        bad_rows = [int(i) + 2 for i in work_df.index[bad_mask][:5]]
        raise ValueError(
            f"Non-numeric or empty values detected in CSV row(s): {bad_rows}."
        )

    preds = chosen_model.predict(X_batch)
    classes = list(getattr(chosen_model, "classes_", bundle["class_labels"]))
    if hasattr(chosen_model, "predict_proba"):
        proba_mat = chosen_model.predict_proba(X_batch)
    else:
        proba_mat = np.zeros((len(X_batch), len(classes)))
        for r_i, p_lbl in enumerate(preds):
            proba_mat[r_i, classes.index(p_lbl)] = 1.0

    crop_profiles = bundle["crop_profiles"]
    rows_out: list[dict[str, Any]] = []
    crop_counts: Counter[str] = Counter()
    scores: list[float] = []
    confs: list[float] = []

    for i in range(len(X_batch)):
        row_vals = X_batch.iloc[i]
        row_probs = proba_mat[i]
        order = np.argsort(row_probs)[::-1]
        pred_crop = str(classes[order[0]])
        alt_crop = str(classes[order[1]]) if len(order) > 1 else pred_crop
        conf_pct = round(float(row_probs[order[0]]) * 100.0, 2)

        stats_map = crop_profiles[pred_crop]["features"]
        aligns = []
        weak_params = []
        for col in FEATURE_COLUMNS:
            a, st, _ = _compute_feature_alignment(col, float(row_vals[col]), stats_map[col])
            aligns.append(a)
            if st in ("Deficit", "Excess"):
                weak_params.append(f"{col} ({st})")
        soil_score = round(float(np.mean(aligns)), 1)

        crop_counts[pred_crop] += 1
        scores.append(soil_score)
        confs.append(conf_pct)

        c_meta = CROP_METADATA.get(pred_crop, {})
        rows_out.append({
            "plot_id": plot_names[i],
            "N": round(float(row_vals["N"]), 1),
            "P": round(float(row_vals["P"]), 1),
            "K": round(float(row_vals["K"]), 1),
            "temperature": round(float(row_vals["temperature"]), 1),
            "humidity": round(float(row_vals["humidity"]), 1),
            "ph": round(float(row_vals["ph"]), 2),
            "rainfall": round(float(row_vals["rainfall"]), 1),
            "predicted_crop": pred_crop,
            "display_name": c_meta.get("display_name", pred_crop.title()),
            "emoji": c_meta.get("emoji", "🌱"),
            "image_url": get_crop_image_url(pred_crop),
            "confidence_pct": conf_pct,
            "alternative_crop": CROP_METADATA.get(alt_crop, {}).get("display_name", alt_crop.title()),
            "soil_health_score": soil_score,
            "primary_action": " | ".join(weak_params) if weak_params else "Balanced Optimal",
        })

    distribution = [
        {
            "crop": crop,
            "display_name": CROP_METADATA.get(crop, {}).get("display_name", crop.title()),
            "emoji": CROP_METADATA.get(crop, {}).get("emoji", "🌱"),
            "count": count,
            "pct": round((count / len(rows_out)) * 100.0, 1),
        }
        for crop, count in crop_counts.most_common()
    ]

    return {
        "model_used": chosen_name,
        "total_rows": len(rows_out),
        "avg_confidence": round(float(np.mean(confs)), 2),
        "avg_soil_score": round(float(np.mean(scores)), 1),
        "flagged_count": sum(1 for r in rows_out if r["primary_action"] != "Balanced Optimal"),
        "crop_distribution": {d["crop"]: d["count"] for d in distribution},
        "distribution_list": distribution,
        "rows": rows_out,
    }


def get_crop_profiles() -> list[dict[str, Any]]:
    """Combine empirical dataset statistics with curated agronomy metadata for all 22 crops."""
    bundle = get_bundle()
    profiles = []
    for crop_key in bundle["class_labels"]:
        emp = bundle["crop_profiles"][crop_key]
        meta = CROP_METADATA.get(crop_key, {})
        feats = emp["features"]
        profiles.append({
            "crop": crop_key,
            "display_name": meta.get("display_name", crop_key.title()),
            "scientific_name": meta.get("scientific_name", ""),
            "category": meta.get("category", "Crop"),
            "season": meta.get("season", "Seasonal"),
            "water_need": meta.get("water_need", "Moderate"),
            "cycle_days": meta.get("cycle_days", "90–120 days"),
            "soil_type": meta.get("soil_type", "Loam"),
            "emoji": meta.get("emoji", "🌱"),
            "image_url": get_crop_image_url(crop_key),
            "accent": meta.get("accent", "#10b981"),
            "summary": meta.get("summary", ""),
            "tips": meta.get("tips", []),
            "count": emp["count"],
            "features": feats,
            "preset_values": {
                col: round(feats[col]["mean"], 1 if col != "ph" else 2)
                for col in FEATURE_KEYS
            },
        })
    return profiles


def get_model_observatory_data() -> dict[str, Any]:
    """Return full benchmark metrics, feature importances, and confusion matrix data."""
    bundle = get_bundle()
    metrics_list = []
    for name, info in bundle["metrics"].items():
        metrics_list.append({
            "name": name,
            "family": info["family"],
            "uses_scaler": info["uses_scaler"],
            "description": info["description"],
            "accuracy_pct": round(info["accuracy"] * 100.0, 2),
            "f1_macro_pct": round(info["f1_macro"] * 100.0, 2),
            "precision_pct": round(info["precision_weighted"] * 100.0, 2),
            "recall_pct": round(info["recall_weighted"] * 100.0, 2),
            "cv_mean_pct": round(info["cv_mean"] * 100.0, 2),
            "cv_std_pct": round(info["cv_std"] * 100.0, 2),
            "cv_scores_pct": [round(s * 100.0, 2) for s in info["cv_scores"]],
            "fit_ms": info["fit_ms"],
            "inference_batch_ms": info["inference_batch_ms"],
            "is_champion": name == bundle["champion_name"],
        })

    champion_info = bundle["metrics"][bundle["champion_name"]]
    return {
        "version": bundle["version"],
        "trained_at": bundle["trained_at"],
        "dataset_rows": bundle["dataset_rows"],
        "train_rows": bundle["train_rows"],
        "test_rows": bundle["test_rows"],
        "num_classes": bundle["num_classes"],
        "class_labels": bundle["class_labels"],
        "champion_name": bundle["champion_name"],
        "models": metrics_list,
        "feature_importances": bundle["feature_importances"],
        "confusion_matrix": champion_info["confusion_matrix"],
        "per_class": champion_info["per_class"],
        "presets": SOIL_PRESETS,
    }
