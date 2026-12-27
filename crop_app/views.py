"""Core Django views for AgroPulse Precision Agronomy & XAI Platform."""

from __future__ import annotations

import io
import json
from collections import Counter

import pandas as pd
from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User
from django.db.models import Avg, Q
from django.http import HttpResponse, HttpResponseBadRequest
from django.shortcuts import get_object_or_404, redirect, render
from django.templatetags.static import static
from django.views.decorators.http import require_GET, require_POST

from .agronomy_data import CROP_METADATA, FEATURE_META, SOIL_PRESETS, get_crop_image_url
from .export_utils import build_csv_response, build_xlsx_response
from .ml_engine import (
    get_bundle,
    get_crop_profiles,
    get_model_observatory_data,
    predict_batch_dataframe,
    predict_with_intelligence,
    retrain_models,
    validate_features,
)
from .models import BatchPredictionJob, PredictionRecord

SAMPLE_BATCH_ROWS = [
    {"plot_id": "North-Delta-01", "N": 88, "P": 44, "K": 41, "temperature": 23.4, "humidity": 82.5, "ph": 6.4, "rainfall": 235},
    {"plot_id": "Deccan-Black-02", "N": 122, "P": 48, "K": 21, "temperature": 24.1, "humidity": 80.2, "ph": 7.1, "rainfall": 82},
    {"plot_id": "Orchard-Ridge-03", "N": 24, "P": 136, "K": 201, "temperature": 22.8, "humidity": 91.5, "ph": 6.0, "rainfall": 114},
    {"plot_id": "Dryland-West-04", "N": 38, "P": 69, "K": 79, "temperature": 19.0, "humidity": 17.5, "ph": 7.3, "rainfall": 78},
    {"plot_id": "Highland-Shade-05", "N": 103, "P": 27, "K": 31, "temperature": 25.5, "humidity": 59.0, "ph": 6.8, "rainfall": 158},
    {"plot_id": "River-Sand-06", "N": 98, "P": 19, "K": 49, "temperature": 25.7, "humidity": 85.4, "ph": 6.5, "rainfall": 50},
    {"plot_id": "Coastal-Grove-07", "N": 24, "P": 17, "K": 31, "temperature": 27.4, "humidity": 95.0, "ph": 5.9, "rainfall": 172},
    {"plot_id": "Valley-Vine-08", "N": 22, "P": 132, "K": 198, "temperature": 23.8, "humidity": 81.8, "ph": 6.1, "rainfall": 69},
    {"plot_id": "Upland-Maize-09", "N": 79, "P": 48, "K": 21, "temperature": 22.5, "humidity": 65.0, "ph": 6.2, "rainfall": 85},
    {"plot_id": "Delta-Fiber-10", "N": 78, "P": 46, "K": 40, "temperature": 24.9, "humidity": 79.6, "ph": 6.7, "rainfall": 175},
    {"plot_id": "Citrus-Terrace-11", "N": 20, "P": 17, "K": 11, "temperature": 22.8, "humidity": 92.1, "ph": 7.0, "rainfall": 110},
    {"plot_id": "Winter-Lentil-12", "N": 19, "P": 68, "K": 20, "temperature": 24.5, "humidity": 64.5, "ph": 6.9, "rainfall": 45},
]


def _seed_demo_history_if_empty(user: User) -> None:
    """Populate realistic sample records for the demo account on first login."""
    if PredictionRecord.objects.filter(user=user).exists():
        return
    demo_seeds = [
        ("Kharif Paddy Block A", {"N": 86, "P": 46, "K": 41, "temperature": 23.8, "humidity": 82.0, "ph": 6.4, "rainfall": 235.0}),
        ("Deccan Vertisol Plot C", {"N": 118, "P": 46, "K": 20, "temperature": 24.2, "humidity": 80.0, "ph": 7.0, "rainfall": 82.0}),
        ("Foothill Orchard Terrace", {"N": 22, "P": 134, "K": 200, "temperature": 22.5, "humidity": 91.0, "ph": 6.0, "rainfall": 112.0}),
        ("Western Ghats Coffee Lot", {"N": 102, "P": 28, "K": 30, "temperature": 25.5, "humidity": 59.0, "ph": 6.8, "rainfall": 158.0}),
    ]
    for field_name, feats in demo_seeds:
        res = predict_with_intelligence(feats)
        PredictionRecord.objects.create(
            user=user,
            field_name=field_name,
            n=feats["N"],
            p=feats["P"],
            k=feats["K"],
            temperature=feats["temperature"],
            humidity=feats["humidity"],
            ph=feats["ph"],
            rainfall=feats["rainfall"],
            model_used=res["model_used"],
            predicted_crop=res["predicted_crop"],
            confidence=res["confidence_pct"],
            soil_health_score=res["soil_health_score"],
            consensus_count=res["consensus"]["count"],
            total_models=res["consensus"]["total"],
            top_alternatives=res["top_k"],
            diagnostics={
                "parameter_diagnostics": res["parameter_diagnostics"],
                "prescriptions": res["prescriptions"],
                "radar": res["radar"],
                "soil_grade": res["soil_grade"],
                "soil_grade_label": res["soil_grade_label"],
            },
            is_starred=(field_name == "Kharif Paddy Block A"),
        )


def register_view(request):
    if request.user.is_authenticated:
        return redirect("home")

    if request.method == "POST":
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user, backend="django.contrib.auth.backends.ModelBackend")
            messages.success(request, f"Welcome to AgroPulse, {user.username}! Your workspace is ready.")
            return redirect("home")
    else:
        form = UserCreationForm()

    return render(request, "registration/register.html", {"form": form})


@require_POST
def demo_login_view(request):
    """Sign into an unprivileged demo account so visitors can evaluate the platform immediately."""
    demo_user, created = User.objects.get_or_create(
        username="demo_agronomist",
        defaults={"is_staff": False, "is_superuser": False, "first_name": "Demo", "last_name": "Agronomist"},
    )
    if created:
        demo_user.set_unusable_password()
        demo_user.save()
    _seed_demo_history_if_empty(demo_user)
    login(request, demo_user, backend="django.contrib.auth.backends.ModelBackend")
    messages.info(request, "Signed in as Demo Agronomist with pre-populated sample plots.")
    return redirect("home")


def index(request):
    bundle = get_bundle()
    if not request.user.is_authenticated:
        champ = bundle["metrics"][bundle["champion_name"]]
        profiles = get_crop_profiles()
        featured_keys = ["rice", "apple", "cotton", "mango", "coffee", "chickpea"]
        featured_crops = [p for p in profiles if p["crop"] in featured_keys]
        return render(request, "landing.html", {
            "champion_name": bundle["champion_name"],
            "champion_cv_pct": round(champ["cv_mean"] * 100.0, 2),
            "num_crops": bundle["num_classes"],
            "dataset_rows": bundle["dataset_rows"],
            "featured_crops": featured_crops,
        })
    return _render_studio(request, bundle)


@login_required(login_url="/accounts/login/")
def studio(request):
    return _render_studio(request, get_bundle())


def _render_studio(request, bundle):
    initial_values = {f["key"]: f["default"] for f in FEATURE_META}
    initial_field_name = ""

    # Optional pre-fill from Crop Encyclopedia (?crop=rice) or History (?record=12)
    crop_param = request.GET.get("crop", "").strip().lower()
    if crop_param and crop_param in bundle["crop_profiles"]:
        prof = bundle["crop_profiles"][crop_param]["features"]
        initial_values = {
            f["key"]: round(prof[f["key"]]["mean"], 1 if f["key"] != "ph" else 2)
            for f in FEATURE_META
        }
        initial_field_name = f"{CROP_METADATA.get(crop_param, {}).get('display_name', crop_param.title())} Target Plot"

    record_param = request.GET.get("record", "").strip()
    if record_param.isdigit():
        rec = PredictionRecord.objects.filter(pk=int(record_param), user=request.user).first()
        if rec:
            initial_values = rec.as_features_dict()
            initial_field_name = rec.field_name

    # Optional direct query overrides (e.g. from AI Copilot counterfactual link)
    override_candidates = {}
    for meta in FEATURE_META:
        k = meta["key"]
        if k in request.GET:
            override_candidates[k] = request.GET[k]
    if len(override_candidates) == len(FEATURE_META):
        parsed_ov, ov_errs = validate_features(override_candidates)
        if parsed_ov and not ov_errs:
            initial_values = parsed_ov
            initial_field_name = request.GET.get("field_name", "AI Target Simulation").strip()[:120]

    # Build initial live preview intelligence
    initial_preview = predict_with_intelligence(initial_values, area_ha=2.5)

    user_qs = PredictionRecord.objects.filter(user=request.user)
    total_predictions = user_qs.count()
    avg_soil_score = user_qs.aggregate(avg=Avg("soil_health_score"))["avg"] or 0.0
    recent_records = user_qs[:5]

    top_crop_row = None
    if total_predictions > 0:
        counts = Counter(user_qs.values_list("predicted_crop", flat=True))
        top_key, top_cnt = counts.most_common(1)[0]
        top_crop_row = {
            "crop": top_key,
            "display_name": CROP_METADATA.get(top_key, {}).get("display_name", top_key.title()),
            "emoji": CROP_METADATA.get(top_key, {}).get("emoji", "🌱"),
            "count": top_cnt,
        }

    champion_metrics = bundle["metrics"][bundle["champion_name"]]

    feature_cards = [
        {**meta, "initial": initial_values[meta["key"]]}
        for meta in FEATURE_META
    ]

    return render(request, "index.html", {
        "feature_cards": feature_cards,
        "feature_meta_json": json.dumps(FEATURE_META),
        "presets": SOIL_PRESETS,
        "presets_json": json.dumps(SOIL_PRESETS),
        "available_models": [
            {
                "name": name,
                "cv_pct": round(info["cv_mean"] * 100.0, 2),
                "acc_pct": round(info["accuracy"] * 100.0, 2),
                "is_champion": name == bundle["champion_name"],
            }
            for name, info in bundle["metrics"].items()
        ],
        "champion_name": bundle["champion_name"],
        "champion_cv_pct": round(champion_metrics["cv_mean"] * 100.0, 2),
        "champion_acc_pct": round(champion_metrics["accuracy"] * 100.0, 2),
        "num_crops": bundle["num_classes"],
        "dataset_rows": bundle["dataset_rows"],
        "initial_field_name": initial_field_name,
        "initial_preview_json": json.dumps(initial_preview),
        "total_predictions": total_predictions,
        "avg_soil_score": round(avg_soil_score, 1),
        "top_crop": top_crop_row,
        "recent_records": recent_records,
    })


@login_required(login_url="/accounts/login/")
def predict(request):
    if request.method != "POST":
        return redirect("home")

    cleaned, errors = validate_features(request.POST)
    if errors or cleaned is None:
        for err in errors:
            messages.error(request, err)
        return redirect("home")

    model_name = request.POST.get("model_name") or None
    field_name = request.POST.get("field_name", "").strip()[:120]
    try:
        area_ha = max(0.1, min(5000.0, float(request.POST.get("area_ha", 2.5))))
    except (TypeError, ValueError):
        area_ha = 2.5

    intel = predict_with_intelligence(cleaned, model_name=model_name, area_ha=area_ha)

    record = PredictionRecord.objects.create(
        user=request.user,
        field_name=field_name,
        n=cleaned["N"],
        p=cleaned["P"],
        k=cleaned["K"],
        temperature=cleaned["temperature"],
        humidity=cleaned["humidity"],
        ph=cleaned["ph"],
        rainfall=cleaned["rainfall"],
        model_used=intel["model_used"],
        predicted_crop=intel["predicted_crop"],
        confidence=intel["confidence_pct"],
        soil_health_score=intel["soil_health_score"],
        consensus_count=intel["consensus"]["count"],
        total_models=intel["consensus"]["total"],
        top_alternatives=intel["top_k"],
        diagnostics={
            "parameter_diagnostics": intel["parameter_diagnostics"],
            "prescriptions": intel["prescriptions"],
            "radar": intel["radar"],
            "soil_grade": intel["soil_grade"],
            "soil_grade_label": intel["soil_grade_label"],
            "area_ha": area_ha,
        },
    )

    return redirect("history_detail", pk=record.pk)


def _render_result_context(record: PredictionRecord) -> dict:
    bundle = get_bundle()
    features = record.as_features_dict()
    area_ha = float((record.diagnostics or {}).get("area_ha", 2.5))
    intel = predict_with_intelligence(features, model_name=record.model_used, area_ha=area_ha)

    benchmark_labels = list(bundle["metrics"].keys())
    benchmark_acc = [round(bundle["metrics"][k]["accuracy"] * 100.0, 2) for k in benchmark_labels]
    benchmark_cv = [round(bundle["metrics"][k]["cv_mean"] * 100.0, 2) for k in benchmark_labels]
    all_crops = [
        {
            "crop": c,
            "display_name": CROP_METADATA.get(c, {}).get("display_name", c.title()),
            "emoji": CROP_METADATA.get(c, {}).get("emoji", "🌱"),
        }
        for c in bundle["class_labels"]
    ]

    return {
        "record": record,
        "intel": intel,
        "intel_json": json.dumps(intel),
        "features_json": json.dumps(features),
        "all_crops": all_crops,
        "result": intel["predicted_crop"],
        "results": {k: v["accuracy"] for k, v in bundle["metrics"].items()},
        "labels": json.dumps(benchmark_labels),
        "values": json.dumps(benchmark_acc),
        "cv_values": json.dumps(benchmark_cv),
        "radar_json": json.dumps(intel["radar"]),
        "topk_json": json.dumps(intel["top_k"]),
        "feature_meta": FEATURE_META,
    }


@login_required(login_url="/accounts/login/")
def history_detail(request, pk: int):
    record = get_object_or_404(PredictionRecord, pk=pk, user=request.user)
    return render(request, "result.html", _render_result_context(record))


@login_required(login_url="/accounts/login/")
def printable_report(request, pk: int):
    record = get_object_or_404(PredictionRecord, pk=pk, user=request.user)
    return render(request, "report_print.html", _render_result_context(record))


@login_required(login_url="/accounts/login/")
def history_list(request):
    qs = PredictionRecord.objects.filter(user=request.user)
    query = request.GET.get("q", "").strip()
    crop_filter = request.GET.get("crop", "").strip().lower()
    starred_only = request.GET.get("starred") == "1"

    if query:
        qs = qs.filter(
            Q(field_name__icontains=query)
            | Q(predicted_crop__icontains=query)
            | Q(notes__icontains=query)
            | Q(model_used__icontains=query)
        )
    if crop_filter:
        qs = qs.filter(predicted_crop=crop_filter)
    if starred_only:
        qs = qs.filter(is_starred=True)

    all_user_records = PredictionRecord.objects.filter(user=request.user)
    crop_counts = Counter(all_user_records.values_list("predicted_crop", flat=True))
    distinct_crops = sorted(crop_counts.keys())

    # Chart payloads
    dist_labels = [CROP_METADATA.get(c, {}).get("display_name", c.title()) for c, _ in crop_counts.most_common(8)]
    dist_values = [cnt for _, cnt in crop_counts.most_common(8)]

    trend_records = list(all_user_records[:15])[::-1]
    trend_labels = [r.field_name[:16] if r.field_name else f"#{r.pk}" for r in trend_records]
    trend_scores = [r.soil_health_score for r in trend_records]
    trend_confs = [r.confidence for r in trend_records]

    return render(request, "history.html", {
        "records": qs[:100],
        "total_count": all_user_records.count(),
        "filtered_count": qs.count(),
        "starred_count": all_user_records.filter(is_starred=True).count(),
        "avg_confidence": round(all_user_records.aggregate(avg=Avg("confidence"))["avg"] or 0.0, 1),
        "avg_soil": round(all_user_records.aggregate(avg=Avg("soil_health_score"))["avg"] or 0.0, 1),
        "distinct_crops": distinct_crops,
        "query": query,
        "crop_filter": crop_filter,
        "starred_only": starred_only,
        "dist_labels_json": json.dumps(dist_labels),
        "dist_values_json": json.dumps(dist_values),
        "trend_labels_json": json.dumps(trend_labels),
        "trend_scores_json": json.dumps(trend_scores),
        "trend_confs_json": json.dumps(trend_confs),
    })


@login_required(login_url="/accounts/login/")
@require_POST
def history_toggle_star(request, pk: int):
    record = get_object_or_404(PredictionRecord, pk=pk, user=request.user)
    record.is_starred = not record.is_starred
    record.save(update_fields=["is_starred"])
    return redirect(request.POST.get("next") or "history_list")


@login_required(login_url="/accounts/login/")
@require_POST
def history_update_notes(request, pk: int):
    record = get_object_or_404(PredictionRecord, pk=pk, user=request.user)
    field_name = request.POST.get("field_name", "").strip()[:120]
    notes = request.POST.get("notes", "").strip()[:2000]
    record.field_name = field_name
    record.notes = notes
    record.save(update_fields=["field_name", "notes"])
    messages.success(request, "Plot details and field notes updated.")
    return redirect("history_detail", pk=record.pk)


@login_required(login_url="/accounts/login/")
@require_POST
def history_delete(request, pk: int):
    record = get_object_or_404(PredictionRecord, pk=pk, user=request.user)
    record.delete()
    messages.info(request, "Prediction record deleted.")
    return redirect("history_list")


def _build_history_export_table(user: User):
    records = PredictionRecord.objects.filter(user=user)
    headers = [
        "ID",
        "Date (UTC)",
        "Field / Plot Name",
        "Recommended Crop",
        "Conf %",
        "Score",
        "Model",
        "Consensus",
        "N",
        "P",
        "K",
        "Temp",
        "Humid",
        "pH",
        "Rain",
        "Starred",
        "Field Notes",
    ]
    rows = []
    for r in records:
        crop_display = CROP_METADATA.get(r.predicted_crop, {}).get(
            "display_name", r.predicted_crop.title()
        )
        rows.append([
            r.pk,
            r.created_at.strftime("%Y-%m-%d %H:%M"),
            r.field_name or f"Plot #{r.pk}",
            crop_display,
            round(float(r.confidence), 2),
            round(float(r.soil_health_score), 1),
            r.model_used,
            f"{r.consensus_count} of {r.total_models}",
            round(float(r.n), 1),
            round(float(r.p), 1),
            round(float(r.k), 1),
            round(float(r.temperature), 1),
            round(float(r.humidity), 1),
            round(float(r.ph), 2),
            round(float(r.rainfall), 1),
            "Yes" if r.is_starred else "No",
            r.notes or "-",
        ])
    return headers, rows


@login_required(login_url="/accounts/login/")
def history_export_csv(request):
    headers, rows = _build_history_export_table(request.user)
    return build_csv_response("agropulse_prediction_history.csv", headers, rows)


@login_required(login_url="/accounts/login/")
def history_export_xlsx(request):
    headers, rows = _build_history_export_table(request.user)
    return build_xlsx_response(
        "agropulse_prediction_history.xlsx",
        "Field History",
        headers,
        rows,
    )


@login_required(login_url="/accounts/login/")
def batch_lab(request):
    bundle = get_bundle()
    batch_result = None
    active_job = None

    if request.method == "POST":
        model_name = request.POST.get("model_name") or bundle["champion_name"]
        run_sample = request.POST.get("run_sample") == "1"

        try:
            if run_sample:
                df = pd.DataFrame(SAMPLE_BATCH_ROWS)
                filename = "regional_12_plots_sample.csv"
            else:
                uploaded = request.FILES.get("csv_file")
                if not uploaded:
                    raise ValueError("Please select a CSV file or click 'Run 12-Plot Sample Batch'.")
                if uploaded.size > 5 * 1024 * 1024:
                    raise ValueError("CSV file must be under 5 MB.")
                raw_bytes = uploaded.read()
                df = pd.read_csv(io.BytesIO(raw_bytes))
                filename = uploaded.name

            batch_result = predict_batch_dataframe(df, model_name=model_name)
            active_job = BatchPredictionJob.objects.create(
                user=request.user,
                filename=filename[:255],
                model_used=batch_result["model_used"],
                total_rows=batch_result["total_rows"],
                avg_confidence=batch_result["avg_confidence"],
                avg_soil_score=batch_result["avg_soil_score"],
                crop_distribution=batch_result["crop_distribution"],
                rows_preview=batch_result["rows"],
            )
            messages.success(
                request,
                f"Processed {batch_result['total_rows']} plots using {batch_result['model_used']}.",
            )
        except Exception as exc:
            messages.error(request, f"Batch processing failed: {exc}")

    recent_jobs = BatchPredictionJob.objects.filter(user=request.user)[:8]
    if active_job is None and request.GET.get("job", "").isdigit():
        active_job = BatchPredictionJob.objects.filter(
            pk=int(request.GET["job"]), user=request.user
        ).first()
        if active_job:
            dist_list = [
                {
                    "crop": c,
                    "display_name": CROP_METADATA.get(c, {}).get("display_name", c.title()),
                    "emoji": CROP_METADATA.get(c, {}).get("emoji", "🌱"),
                    "count": cnt,
                    "pct": round((cnt / max(active_job.total_rows, 1)) * 100.0, 1),
                }
                for c, cnt in sorted(active_job.crop_distribution.items(), key=lambda kv: kv[1], reverse=True)
            ]
            batch_result = {
                "model_used": active_job.model_used,
                "total_rows": active_job.total_rows,
                "avg_confidence": active_job.avg_confidence,
                "avg_soil_score": active_job.avg_soil_score,
                "flagged_count": sum(
                    1 for r in active_job.rows_preview if r.get("primary_action") != "Balanced Optimal"
                ),
                "distribution_list": dist_list,
                "rows": active_job.rows_preview,
            }

    dist_labels = [d["display_name"] for d in batch_result["distribution_list"]] if batch_result else []
    dist_counts = [d["count"] for d in batch_result["distribution_list"]] if batch_result else []

    return render(request, "batch.html", {
        "available_models": list(bundle["models"].keys()),
        "champion_name": bundle["champion_name"],
        "batch_result": batch_result,
        "active_job": active_job,
        "recent_jobs": recent_jobs,
        "dist_labels_json": json.dumps(dist_labels),
        "dist_counts_json": json.dumps(dist_counts),
    })


def _build_sample_table():
    headers = ["Plot ID", "N", "P", "K", "Temp", "Humid", "Soil pH", "Rain"]
    rows = [
        [
            r["plot_id"], r["N"], r["P"], r["K"],
            r["temperature"], r["humidity"], r["ph"], r["rainfall"],
        ]
        for r in SAMPLE_BATCH_ROWS
    ]
    return headers, rows


@login_required(login_url="/accounts/login/")
def batch_sample_csv(request):
    headers, rows = _build_sample_table()
    return build_csv_response("agropulse_sample_plots.csv", headers, rows)


@login_required(login_url="/accounts/login/")
def batch_sample_xlsx(request):
    headers, rows = _build_sample_table()
    return build_xlsx_response("agropulse_sample_plots.xlsx", "Sample Plots", headers, rows)


def _build_batch_export_table(job: BatchPredictionJob):
    headers = [
        "Plot ID",
        "Recommended Crop",
        "Runner-Up",
        "Conf %",
        "Score",
        "N",
        "P",
        "K",
        "Temp",
        "Humid",
        "pH",
        "Rain",
        "Primary Action",
    ]
    rows = []
    for row in job.rows_preview:
        action = str(row.get("primary_action", "Balanced Optimal")).replace(", ", " | ")
        rows.append([
            row.get("plot_id", ""),
            row.get("display_name") or str(row.get("predicted_crop", "")).title(),
            row.get("alternative_crop", ""),
            round(float(row.get("confidence_pct", 0.0)), 2),
            round(float(row.get("soil_health_score", 0.0)), 1),
            round(float(row.get("N", 0.0)), 1),
            round(float(row.get("P", 0.0)), 1),
            round(float(row.get("K", 0.0)), 1),
            round(float(row.get("temperature", 0.0)), 1),
            round(float(row.get("humidity", 0.0)), 1),
            round(float(row.get("ph", 0.0)), 2),
            round(float(row.get("rainfall", 0.0)), 1),
            action,
        ])
    return headers, rows


@login_required(login_url="/accounts/login/")
def batch_export_csv(request, job_id: int):
    job = get_object_or_404(BatchPredictionJob, pk=job_id, user=request.user)
    if not job.rows_preview:
        return HttpResponseBadRequest("No rows stored for this batch job.")
    headers, rows = _build_batch_export_table(job)
    return build_csv_response(f"batch_{job.pk}_predictions.csv", headers, rows)


@login_required(login_url="/accounts/login/")
def batch_export_xlsx(request, job_id: int):
    job = get_object_or_404(BatchPredictionJob, pk=job_id, user=request.user)
    if not job.rows_preview:
        return HttpResponseBadRequest("No rows stored for this batch job.")
    headers, rows = _build_batch_export_table(job)
    return build_xlsx_response(
        f"batch_{job.pk}_predictions.xlsx",
        f"Batch {job.pk} Results",
        headers,
        rows,
    )


def model_observatory(request):
    obs = get_model_observatory_data()
    model_names = [m["name"] for m in obs["models"]]
    acc_scores = [m["accuracy_pct"] for m in obs["models"]]
    cv_scores = [m["cv_mean_pct"] for m in obs["models"]]
    f1_scores = [m["f1_macro_pct"] for m in obs["models"]]

    feat_labels = [f["feature"] for f in obs["feature_importances"]]
    feat_perm = [round(f["permutation_importance"] * 100.0, 2) for f in obs["feature_importances"]]
    feat_gini = [round(f["gini_importance"] * 100.0, 2) for f in obs["feature_importances"]]

    per_class_rows = [
        {
            "crop": crop,
            "display_name": CROP_METADATA.get(crop, {}).get("display_name", crop.title()),
            "emoji": CROP_METADATA.get(crop, {}).get("emoji", "🌱"),
            "image_url": get_crop_image_url(crop),
            "precision_pct": round(stats["precision"] * 100.0, 1),
            "recall_pct": round(stats["recall"] * 100.0, 1),
            "f1_pct": round(stats["f1"] * 100.0, 1),
            "support": stats["support"],
        }
        for crop, stats in obs["per_class"].items()
    ]

    return render(request, "models_observatory.html", {
        "obs": obs,
        "per_class_rows": per_class_rows,
        "model_names_json": json.dumps(model_names),
        "acc_scores_json": json.dumps(acc_scores),
        "cv_scores_json": json.dumps(cv_scores),
        "f1_scores_json": json.dumps(f1_scores),
        "feat_labels_json": json.dumps(feat_labels),
        "feat_perm_json": json.dumps(feat_perm),
        "feat_gini_json": json.dumps(feat_gini),
        "cm_json": json.dumps(obs["confusion_matrix"]),
        "class_labels_json": json.dumps(obs["class_labels"]),
    })


@login_required(login_url="/accounts/login/")
@require_POST
def trigger_retrain(request):
    bundle = retrain_models()
    messages.success(
        request,
        f"Re-trained all {len(bundle['models'])} ML pipelines across {bundle['dataset_rows']} samples. "
        f"Champion: {bundle['champion_name']}.",
    )
    return redirect("model_observatory")


def crop_encyclopedia(request):
    profiles = get_crop_profiles()
    categories = sorted({p["category"] for p in profiles})
    return render(request, "crops.html", {
        "profiles": profiles,
        "profiles_json": json.dumps(profiles),
        "categories": categories,
    })


@require_GET
def robots_txt(request):
    base_url = f"{request.scheme}://{request.get_host()}"
    lines = [
        "User-agent: *",
        "Allow: /",
        "Allow: /crops/",
        "Allow: /models/",
        "Allow: /accounts/login/",
        "Allow: /accounts/register/",
        "Disallow: /admin/",
        "Disallow: /history/",
        "Disallow: /batch/",
        "Disallow: /api/",
        f"Sitemap: {base_url}/sitemap.xml",
    ]
    return HttpResponse("\n".join(lines) + "\n", content_type="text/plain")


@require_GET
def sitemap_xml(request):
    base_url = f"{request.scheme}://{request.get_host()}"
    public_paths = [
        ("/", "weekly", "1.0"),
        ("/crops/", "weekly", "0.9"),
        ("/models/", "weekly", "0.8"),
        ("/accounts/login/", "monthly", "0.5"),
        ("/accounts/register/", "monthly", "0.5"),
    ]
    urls_xml = "".join(
        f"<url><loc>{base_url}{path}</loc><changefreq>{freq}</changefreq><priority>{prio}</priority></url>"
        for path, freq, prio in public_paths
    )
    xml_body = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        f"{urls_xml}"
        "</urlset>"
    )
    return HttpResponse(xml_body, content_type="application/xml")


@require_GET
def favicon_redirect(request):
    return redirect(static("crop_app/images/favicon.svg"), permanent=True)


@login_required(login_url="/accounts/login/")
def api_playground(request):
    bundle = get_bundle()
    return render(request, "api_docs.html", {
        "available_models": list(bundle["models"].keys()),
        "champion_name": bundle["champion_name"],
        "presets": SOIL_PRESETS,
    })
