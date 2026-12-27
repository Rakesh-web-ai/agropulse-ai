"""Expose SEO & site verification settings safely to templates."""

from django.conf import settings


def seo_settings(request):
    return {
        "GOOGLE_SITE_VERIFICATION": getattr(settings, "GOOGLE_SITE_VERIFICATION", ""),
    }
