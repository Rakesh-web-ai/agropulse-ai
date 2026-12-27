from django.contrib.auth.models import User
from django.db import models

from .agronomy_data import CROP_METADATA, get_crop_image_url


class PredictionRecord(models.Model):
    """Persisted soil & weather crop recommendation with XAI diagnostics."""

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="predictions")
    field_name = models.CharField(max_length=120, blank=True, default="")
    n = models.FloatField()
    p = models.FloatField()
    k = models.FloatField()
    temperature = models.FloatField()
    humidity = models.FloatField()
    ph = models.FloatField()
    rainfall = models.FloatField()

    model_used = models.CharField(max_length=64, default="Random Forest")
    predicted_crop = models.CharField(max_length=64, db_index=True)
    confidence = models.FloatField(default=0.0)
    soil_health_score = models.FloatField(default=0.0)
    consensus_count = models.PositiveSmallIntegerField(default=1)
    total_models = models.PositiveSmallIntegerField(default=8)

    top_alternatives = models.JSONField(default=list)
    diagnostics = models.JSONField(default=dict)
    notes = models.TextField(blank=True, default="")
    is_starred = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        label = self.field_name or f"Plot #{self.pk}"
        return f"{label} -> {self.predicted_crop} ({self.confidence:.1f}%)"

    def as_features_dict(self) -> dict[str, float]:
        return {
            "N": self.n,
            "P": self.p,
            "K": self.k,
            "temperature": self.temperature,
            "humidity": self.humidity,
            "ph": self.ph,
            "rainfall": self.rainfall,
        }

    @property
    def crop_image_url(self) -> str:
        return get_crop_image_url(self.predicted_crop)

    @property
    def crop_display(self) -> str:
        return CROP_METADATA.get(self.predicted_crop, {}).get(
            "display_name", self.predicted_crop.title()
        )


class BatchPredictionJob(models.Model):
    """Tracks bulk CSV field inference runs and aggregate analytics."""

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="batch_jobs")
    filename = models.CharField(max_length=255)
    model_used = models.CharField(max_length=64, default="Random Forest")
    total_rows = models.PositiveIntegerField(default=0)
    avg_confidence = models.FloatField(default=0.0)
    avg_soil_score = models.FloatField(default=0.0)
    crop_distribution = models.JSONField(default=dict)
    rows_preview = models.JSONField(default=list)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.filename} ({self.total_rows} plots)"
