"""RESTful JSON API v1 endpoints for real-time crop intelligence & telemetry."""

from __future__ import annotations

import json
from functools import wraps

from django.http import JsonResponse
from django.views.decorators.http import require_GET, require_http_methods

from .ai_copilot import answer_copilot_query
from .ml_engine import (
    get_bundle,
    get_crop_profiles,
    get_model_observatory_data,
    optimize_counterfactual,
    predict_with_intelligence,
    validate_features,
)
from .models import PredictionRecord


def api_login_required(view_func):
    """Return HTTP 401 JSON instead of HTML redirect for unauthenticated API calls."""
    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return JsonResponse(
                {"error": "Authentication required. Sign in or use demo session."},
                status=401,
            )
        return view_func(request, *args, **kwargs)

    return _wrapped


@require_GET
def api_health(request):
    bundle = get_bundle()
    return JsonResponse({
        "status": "ok",
        "version": bundle["version"],
        "champion_model": bundle["champion_name"],
        "available_models": list(bundle["models"].keys()),
        "num_crops": bundle["num_classes"],
        "dataset_rows": bundle["dataset_rows"],
        "trained_at": bundle["trained_at"],
    })


@api_login_required
@require_http_methods(["POST"])
def api_predict(request):
    try:
        payload = json.loads(request.body.decode("utf-8")) if request.body else request.POST.dict()
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    cleaned, errors = validate_features(payload)
    if errors or cleaned is None:
        return JsonResponse({"error": "Validation failed", "details": errors}, status=400)

    model_name = payload.get("model_name")
    try:
        area_ha = max(0.1, min(5000.0, float(payload.get("area_ha", 1.0))))
    except (TypeError, ValueError):
        area_ha = 1.0

    result = predict_with_intelligence(cleaned, model_name=model_name, area_ha=area_ha)

    record_id = None
    if bool(payload.get("save", False)):
        rec = PredictionRecord.objects.create(
            user=request.user,
            field_name=str(payload.get("field_name", "")).strip()[:120],
            n=cleaned["N"],
            p=cleaned["P"],
            k=cleaned["K"],
            temperature=cleaned["temperature"],
            humidity=cleaned["humidity"],
            ph=cleaned["ph"],
            rainfall=cleaned["rainfall"],
            model_used=result["model_used"],
            predicted_crop=result["predicted_crop"],
            confidence=result["confidence_pct"],
            soil_health_score=result["soil_health_score"],
            consensus_count=result["consensus"]["count"],
            total_models=result["consensus"]["total"],
            top_alternatives=result["top_k"],
            diagnostics={
                "parameter_diagnostics": result["parameter_diagnostics"],
                "prescriptions": result["prescriptions"],
                "radar": result["radar"],
                "soil_grade": result["soil_grade"],
                "soil_grade_label": result["soil_grade_label"],
                "area_ha": area_ha,
            },
        )
        record_id = rec.pk

    result["saved_record_id"] = record_id
    return JsonResponse(result)


@api_login_required
@require_http_methods(["POST"])
def api_counterfactual(request):
    try:
        payload = json.loads(request.body.decode("utf-8")) if request.body else request.POST.dict()
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    cleaned, errors = validate_features(payload)
    if errors or cleaned is None:
        return JsonResponse({"error": "Validation failed", "details": errors}, status=400)

    target_crop = str(payload.get("target_crop", "")).strip().lower()
    if not target_crop:
        return JsonResponse({"error": "target_crop is required."}, status=400)

    try:
        cf = optimize_counterfactual(cleaned, target_crop, model_name=payload.get("model_name"))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    return JsonResponse(cf)


@api_login_required
@require_http_methods(["POST"])
def api_chat(request):
    try:
        payload = json.loads(request.body.decode("utf-8")) if request.body else request.POST.dict()
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    message = str(payload.get("message", "")).strip()
    if not message:
        return JsonResponse({"error": "Please enter a question for AgroPulse AI Copilot."}, status=400)

    try:
        area_ha = max(0.1, min(5000.0, float(payload.get("area_ha", 1.0))))
    except (TypeError, ValueError):
        area_ha = 1.0

    response_data = answer_copilot_query(
        message=message[:1200],
        context_features=payload.get("context_features"),
        user=request.user,
        model_name=payload.get("model_name"),
        area_ha=area_ha,
    )
    return JsonResponse(response_data)


@api_login_required
@require_GET
def api_models(request):
    data = get_model_observatory_data()
    return JsonResponse({
        "version": data["version"],
        "trained_at": data["trained_at"],
        "dataset_rows": data["dataset_rows"],
        "num_classes": data["num_classes"],
        "champion_name": data["champion_name"],
        "models": data["models"],
        "feature_importances": data["feature_importances"],
    })


@api_login_required
@require_GET
def api_crops(request):
    profiles = get_crop_profiles()
    return JsonResponse({"count": len(profiles), "crops": profiles})


@api_login_required
@require_GET
def api_crop_detail(request, crop_name: str):
    key = crop_name.strip().lower()
    for profile in get_crop_profiles():
        if profile["crop"] == key:
            return JsonResponse(profile)
    return JsonResponse({"error": f"Unknown crop '{crop_name}'."}, status=404)


@api_login_required
@require_GET
def api_history(request):
    qs = PredictionRecord.objects.filter(user=request.user)[:50]
    items = [
        {
            "id": rec.pk,
            "field_name": rec.field_name or f"Plot #{rec.pk}",
            "predicted_crop": rec.predicted_crop,
            "confidence_pct": rec.confidence,
            "soil_health_score": rec.soil_health_score,
            "model_used": rec.model_used,
            "consensus": f"{rec.consensus_count}/{rec.total_models}",
            "is_starred": rec.is_starred,
            "features": rec.as_features_dict(),
            "created_at": rec.created_at.isoformat(),
        }
        for rec in qs
    ]
    return JsonResponse({"count": len(items), "results": items})
