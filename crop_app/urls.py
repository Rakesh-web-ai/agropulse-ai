from django.urls import path

from . import api_views, views

urlpatterns = [
    # Public Landing, SEO & Studio
    path("", views.index, name="home"),
    path("studio/", views.studio, name="studio"),
    path("predict/", views.predict, name="predict"),
    path("robots.txt", views.robots_txt, name="robots_txt"),
    path("sitemap.xml", views.sitemap_xml, name="sitemap_xml"),
    path("favicon.ico", views.favicon_redirect, name="favicon_ico"),

    # Authentication extras
    path("accounts/register/", views.register_view, name="register"),
    path("accounts/demo/", views.demo_login_view, name="demo_login"),

    # Field History, Reports & Exports
    path("history/", views.history_list, name="history_list"),
    path("history/export.csv", views.history_export_csv, name="history_export_csv"),
    path("history/export.xlsx", views.history_export_xlsx, name="history_export_xlsx"),
    path("history/<int:pk>/", views.history_detail, name="history_detail"),
    path("history/<int:pk>/report/", views.printable_report, name="printable_report"),
    path("history/<int:pk>/star/", views.history_toggle_star, name="history_toggle_star"),
    path("history/<int:pk>/notes/", views.history_update_notes, name="history_update_notes"),
    path("history/<int:pk>/delete/", views.history_delete, name="history_delete"),

    # Batch CSV Inference Lab
    path("batch/", views.batch_lab, name="batch_lab"),
    path("batch/sample.csv", views.batch_sample_csv, name="batch_sample_csv"),
    path("batch/sample.xlsx", views.batch_sample_xlsx, name="batch_sample_xlsx"),
    path("batch/export/<int:job_id>.csv", views.batch_export_csv, name="batch_export_csv"),
    path("batch/export/<int:job_id>.xlsx", views.batch_export_xlsx, name="batch_export_xlsx"),

    # ML Observatory, Crop Encyclopedia & REST API Docs
    path("models/", views.model_observatory, name="model_observatory"),
    path("models/retrain/", views.trigger_retrain, name="trigger_retrain"),
    path("crops/", views.crop_encyclopedia, name="crop_encyclopedia"),
    path("api-docs/", views.api_playground, name="api_playground"),

    # RESTful JSON API v1
    path("api/v1/health/", api_views.api_health, name="api_health"),
    path("api/v1/predict/", api_views.api_predict, name="api_predict"),
    path("api/v1/counterfactual/", api_views.api_counterfactual, name="api_counterfactual"),
    path("api/v1/chat/", api_views.api_chat, name="api_chat"),
    path("api/v1/models/", api_views.api_models, name="api_models"),
    path("api/v1/crops/", api_views.api_crops, name="api_crops"),
    path("api/v1/crops/<str:crop_name>/", api_views.api_crop_detail, name="api_crop_detail"),
    path("api/v1/history/", api_views.api_history, name="api_history"),
]
