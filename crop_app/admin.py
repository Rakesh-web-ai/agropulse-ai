from django.contrib import admin

from .models import BatchPredictionJob, PredictionRecord


@admin.register(PredictionRecord)
class PredictionRecordAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "user",
        "field_name",
        "predicted_crop",
        "confidence",
        "soil_health_score",
        "model_used",
        "is_starred",
        "created_at",
    )
    list_filter = ("predicted_crop", "model_used", "is_starred", "created_at")
    search_fields = ("field_name", "predicted_crop", "user__username", "notes")
    readonly_fields = ("created_at",)


@admin.register(BatchPredictionJob)
class BatchPredictionJobAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "user",
        "filename",
        "model_used",
        "total_rows",
        "avg_confidence",
        "avg_soil_score",
        "created_at",
    )
    list_filter = ("model_used", "created_at")
    search_fields = ("filename", "user__username")
    readonly_fields = ("created_at",)
