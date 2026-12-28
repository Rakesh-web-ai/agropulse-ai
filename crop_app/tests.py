import io
import json
import xml.etree.ElementTree as ET
import zipfile

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase
from django.urls import reverse

from .models import BatchPredictionJob, PredictionRecord


class AgroPulsePlatformTests(TestCase):
    def setUp(self):
        self.client = Client()
        self.user = User.objects.create_user(username="tester", password="StrongPassword123!")

    def test_public_health_endpoint(self):
        resp = self.client.get(reverse("api_health"))
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["num_crops"], 22)
        self.assertEqual(payload["dataset_rows"], 2200)
        self.assertIn("Random Forest", payload["available_models"])

    def test_unauthenticated_redirects_and_api_401(self):
        studio_resp = self.client.get(reverse("studio"))
        self.assertEqual(studio_resp.status_code, 302)
        self.assertIn("/accounts/login/", studio_resp.url)

        for protected in ["history_list", "batch_lab", "api_playground"]:
            resp = self.client.get(reverse(protected))
            self.assertEqual(resp.status_code, 302)

        retrain_resp = self.client.post(reverse("trigger_retrain"))
        self.assertEqual(retrain_resp.status_code, 302)

        api_resp = self.client.post(
            reverse("api_predict"),
            data=json.dumps({"N": 90, "P": 42, "K": 43, "temperature": 22, "humidity": 82, "ph": 6.5, "rainfall": 220}),
            content_type="application/json",
        )
        self.assertEqual(api_resp.status_code, 401)

    def test_seo_landing_sitemap_robots_and_public_pages(self):
        landing = self.client.get(reverse("home"))
        self.assertEqual(landing.status_code, 200)
        self.assertContains(landing, "application/ld+json")
        self.assertContains(landing, 'meta name="description"')
        self.assertContains(landing, "soil_sensor.jpg")
        self.assertContains(landing, "Agricultural_drone_spraying_on_paddy_field.jpg")

        for pub_name in ["crop_encyclopedia", "model_observatory"]:
            pub_resp = self.client.get(reverse(pub_name))
            self.assertEqual(pub_resp.status_code, 200)

        robots = self.client.get(reverse("robots_txt"))
        self.assertEqual(robots.status_code, 200)
        self.assertContains(robots, "Sitemap:")

        sitemap = self.client.get(reverse("sitemap_xml"))
        self.assertEqual(sitemap.status_code, 200)
        root = ET.fromstring(sitemap.content)
        self.assertTrue(root.tag.endswith("urlset"))

        fav = self.client.get(reverse("favicon_ico"))
        self.assertEqual(fav.status_code, 301)

    def test_demo_login_seeds_sample_history(self):
        resp = self.client.post(reverse("demo_login"))
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(resp.url, reverse("home"))
        demo_user = User.objects.get(username="demo_agronomist")
        self.assertFalse(demo_user.is_staff)
        self.assertGreaterEqual(PredictionRecord.objects.filter(user=demo_user).count(), 4)

    def test_registration_flow(self):
        resp = self.client.post(
            reverse("register"),
            {
                "username": "new_agronomist",
                "password1": "AgroSecure99!",
                "password2": "AgroSecure99!",
            },
        )
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(User.objects.filter(username="new_agronomist").exists())

    def test_prediction_creation_report_notes_star_and_delete(self):
        self.client.force_login(self.user)
        resp = self.client.post(
            reverse("predict"),
            {
                "field_name": "Delta Trial 1",
                "model_name": "Random Forest",
                "N": 86,
                "P": 46,
                "K": 41,
                "temperature": 23.8,
                "humidity": 82.0,
                "ph": 6.4,
                "rainfall": 235.0,
            },
        )
        self.assertEqual(resp.status_code, 302)
        record = PredictionRecord.objects.get(user=self.user)
        self.assertEqual(record.predicted_crop, "rice")
        self.assertEqual(record.field_name, "Delta Trial 1")
        self.assertGreater(record.confidence, 50.0)
        self.assertGreater(record.soil_health_score, 50.0)

        detail_resp = self.client.get(reverse("history_detail", args=[record.pk]))
        self.assertEqual(detail_resp.status_code, 200)
        self.assertContains(detail_resp, "Rice (Paddy)")
        self.assertContains(detail_resp, "8-Pipeline Consensus Verification")

        print_resp = self.client.get(reverse("printable_report", args=[record.pk]))
        self.assertEqual(print_resp.status_code, 200)
        self.assertContains(print_resp, "Agronomic Recommendation Certificate")

        self.client.post(reverse("history_toggle_star", args=[record.pk]))
        record.refresh_from_db()
        self.assertTrue(record.is_starred)

        self.client.post(
            reverse("history_update_notes", args=[record.pk]),
            {"field_name": "Delta Trial 1A", "notes": "Checked soil moisture"},
        )
        record.refresh_from_db()
        self.assertEqual(record.field_name, "Delta Trial 1A")
        self.assertEqual(record.notes, "Checked soil moisture")

        csv_resp = self.client.get(reverse("history_export_csv"))
        self.assertEqual(csv_resp.status_code, 200)
        self.assertTrue(csv_resp.content.startswith(b"\xef\xbb\xbf"))
        csv_text = csv_resp.content.decode("utf-8-sig")
        self.assertIn("Field / Plot Name", csv_text)
        self.assertIn("Delta Trial 1A", csv_text)

        xlsx_resp = self.client.get(reverse("history_export_xlsx"))
        self.assertEqual(xlsx_resp.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(xlsx_resp.content), "r") as zf:
            self.assertIn("xl/worksheets/sheet1.xml", zf.namelist())
            sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
            self.assertTrue(sheet_root.tag.endswith("worksheet"))

        self.client.post(reverse("history_delete", args=[record.pk]))
        self.assertFalse(PredictionRecord.objects.filter(pk=record.pk).exists())

    def test_api_predict_validation_and_telemetry(self):
        self.client.force_login(self.user)

        bad = self.client.post(
            reverse("api_predict"),
            data=json.dumps({"N": -5, "P": 40, "K": 40, "temperature": 25, "humidity": 80, "ph": 20, "rainfall": 100}),
            content_type="application/json",
        )
        self.assertEqual(bad.status_code, 400)
        self.assertIn("details", bad.json())

        good = self.client.post(
            reverse("api_predict"),
            data=json.dumps({
                "N": 22, "P": 134, "K": 200, "temperature": 22.5,
                "humidity": 91.0, "ph": 6.0, "rainfall": 112.0,
                "model_name": "LightGBM", "save": True, "field_name": "API Orchard",
            }),
            content_type="application/json",
        )
        self.assertEqual(good.status_code, 200)
        data = good.json()
        self.assertEqual(data["predicted_crop"], "apple")
        self.assertEqual(len(data["top_k"]), 5)
        self.assertEqual(len(data["consensus"]["votes"]), 8)
        self.assertEqual(len(data["parameter_diagnostics"]), 7)
        self.assertIsNotNone(data["saved_record_id"])

        for endpoint in ["api_models", "api_crops", "api_history"]:
            r = self.client.get(reverse(endpoint))
            self.assertEqual(r.status_code, 200)

        crop_r = self.client.get(reverse("api_crop_detail", args=["apple"]))
        self.assertEqual(crop_r.status_code, 200)
        self.assertEqual(crop_r.json()["crop"], "apple")

    def test_batch_csv_sample_and_upload(self):
        self.client.force_login(self.user)

        sample_csv_resp = self.client.get(reverse("batch_sample_csv"))
        self.assertEqual(sample_csv_resp.status_code, 200)
        sample_lines = sample_csv_resp.content.decode("utf-8-sig").splitlines()
        self.assertEqual(len(sample_lines), 13)
        self.assertLessEqual(max(len(ln) for ln in sample_lines), 78)

        sample_xlsx_resp = self.client.get(reverse("batch_sample_xlsx"))
        self.assertEqual(sample_xlsx_resp.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(sample_xlsx_resp.content), "r") as zf:
            self.assertIn("xl/worksheets/sheet1.xml", zf.namelist())

        sample_resp = self.client.post(reverse("batch_lab"), {"run_sample": "1", "model_name": "Random Forest"})
        self.assertEqual(sample_resp.status_code, 200)
        job = BatchPredictionJob.objects.get(user=self.user)
        self.assertEqual(job.total_rows, 12)

        export_resp = self.client.get(reverse("batch_export_csv", args=[job.pk]))
        self.assertEqual(export_resp.status_code, 200)
        self.assertTrue(export_resp.content.startswith(b"\xef\xbb\xbf"))
        export_text = export_resp.content.decode("utf-8-sig")
        self.assertIn("Recommended Crop", export_text)

        xlsx_resp = self.client.get(reverse("batch_export_xlsx", args=[job.pk]))
        self.assertEqual(xlsx_resp.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(xlsx_resp.content), "r") as zf:
            for member in ["xl/workbook.xml", "xl/styles.xml", "xl/worksheets/sheet1.xml"]:
                self.assertIn(member, zf.namelist())
                ET.fromstring(zf.read(member))

        # Verify exported neat-header CSV can be re-uploaded seamlessly into Batch Lab
        reupload = SimpleUploadedFile("reupload.csv", export_resp.content, content_type="text/csv")
        re_resp = self.client.post(reverse("batch_lab"), {"csv_file": reupload, "model_name": "Random Forest"})
        self.assertEqual(re_resp.status_code, 200)

        csv_body = (
            "plot_id,N,P,K,temperature,humidity,ph,rainfall\n"
            "Plot-X,90,42,43,21,82,6.5,205\n"
            "Plot-Y,120,45,20,24,80,7.0,80\n"
        )
        upload = SimpleUploadedFile("fields.csv", csv_body.encode("utf-8"), content_type="text/csv")
        up_resp = self.client.post(reverse("batch_lab"), {"csv_file": upload, "model_name": "Extra Trees"})
        self.assertEqual(up_resp.status_code, 200)
        self.assertEqual(BatchPredictionJob.objects.filter(user=self.user).count(), 3)

    def test_observatory_encyclopedia_and_api_docs_views(self):
        self.client.force_login(self.user)
        for view_name in ["home", "history_list", "batch_lab", "model_observatory", "crop_encyclopedia", "api_playground"]:
            resp = self.client.get(reverse(view_name))
            self.assertEqual(resp.status_code, 200, f"{view_name} failed")
            if view_name == "home":
                self.assertContains(resp, "sidebarCollapseBtn")
                self.assertContains(resp, "mobile-bottom-nav")
                self.assertContains(resp, "mobilePreviewName")
                self.assertContains(resp, "aiCopilotDrawer")
                self.assertContains(resp, "aiCopilotExpand")
                self.assertContains(resp, "aiCopilotExport")
                self.assertContains(resp, "aiCopilotSwitchToggle")

        crops_json = self.client.get(reverse("api_crops")).json()
        self.assertEqual(crops_json["count"], 22)
        for crop_item in crops_json["crops"]:
            self.assertTrue(crop_item["image_url"].startswith(("/static/", "https://commons.wikimedia.org/")))

    def test_advanced_ai_anomaly_counterfactual_and_copilot_chat(self):
        self.client.force_login(self.user)

        # Realistic VPD, anomaly detection & farm economics in predict API
        resp = self.client.post(
            reverse("api_predict"),
            data=json.dumps({
                "N": 86, "P": 46, "K": 41, "temperature": 23.8,
                "humidity": 82.0, "ph": 6.4, "rainfall": 235.0, "area_ha": 4.0,
            }),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("vpd_kpa", body["telemetry"])
        self.assertEqual(body["anomaly"]["status"], "In-Distribution")
        self.assertEqual(body["farm_plan"]["area_ha"], 4.0)
        self.assertGreater(len(body["rotation"]["partners"]), 0)

        # Out-of-distribution sensor anomaly check
        ood_resp = self.client.post(
            reverse("api_predict"),
            data=json.dumps({
                "N": 295, "P": 295, "K": 395, "temperature": 55.0,
                "humidity": 5.0, "ph": 1.2, "rainfall": 950.0,
            }),
            content_type="application/json",
        )
        self.assertEqual(ood_resp.status_code, 200)
        self.assertEqual(ood_resp.json()["anomaly"]["status"], "Out-of-Distribution Anomaly")

        # Counterfactual AI optimizer: switch Rice plot toward Cotton
        cf_resp = self.client.post(
            reverse("api_counterfactual"),
            data=json.dumps({
                "N": 86, "P": 46, "K": 41, "temperature": 23.8,
                "humidity": 82.0, "ph": 6.4, "rainfall": 235.0,
                "target_crop": "cotton",
            }),
            content_type="application/json",
        )
        self.assertEqual(cf_resp.status_code, 200)
        cf_data = cf_resp.json()
        self.assertEqual(cf_data["after_crop"], "cotton")
        self.assertGreater(cf_data["after_prob_pct"], cf_data["before_prob_pct"])
        self.assertGreater(len(cf_data["deltas"]), 0)

        # AI Copilot Chatbox multi-intent tests
        ctx = {"N": 86, "P": 46, "K": 41, "temperature": 23.8, "humidity": 82.0, "ph": 6.4, "rainfall": 235.0}
        for prompt, expected_intent in [
            ("How can I switch to Cotton?", "counterfactual"),
            ("How many fertilizer bags for 3 ha?", "farm_economics"),
            ("Check VPD & anomaly status", "telemetry_anomaly"),
            ("Suggest next-season rotation", "rotation"),
            ("N=22 P=134 K=200 temp=22.5 humidity=91 ph=6.0 rain=112", "full_briefing"),
        ]:
            chat_r = self.client.post(
                reverse("api_chat"),
                data=json.dumps({"message": prompt, "context_features": ctx, "area_ha": 2.5}),
                content_type="application/json",
            )
            self.assertEqual(chat_r.status_code, 200)
            chat_json = chat_r.json()
            self.assertEqual(chat_json["intent"], expected_intent)
            self.assertGreater(len(chat_json["cards"]), 0)
            if expected_intent in ("counterfactual", "farm_economics", "rotation", "full_briefing"):
                self.assertTrue(chat_json["cards"][0].get("image_url"))
            if expected_intent in ("counterfactual", "full_briefing"):
                self.assertGreater(len(chat_json["cards"][0].get("bars", [])), 0)
