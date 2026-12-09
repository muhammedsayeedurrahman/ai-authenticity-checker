"""Tests for core/reports.py — forensic report builder and renderers."""

from __future__ import annotations

import base64
import io
import sys
import types

import pytest
from PIL import Image

import core.reports as reports
from core.reports import (
    VERDICT_COLORS,
    _confidence_to_float,
    _generate_recommendations,
    _generate_warnings,
    _render_inline_report,
    build_forensic_report,
    generate_html_report,
    generate_pdf_report,
    image_to_base64,
)
from core.types import ExifMetadata

PAYLOAD = "<script>alert(1)</script>"
RESULT = {
    "media_type": "image",
    "verdict": "AI-GENERATED",
    "confidence": "HIGH",
    "risk_level": "HIGH",
    "risk_score": 0.9,
    "fusion_mode": "learned",
    "models_used": 4,
    "face_detected": True,
    "processing_time_ms": 123.0,
    "explanation": "Looks synthetic.",
    "model_scores": {"vit": 0.9, "dino": 0.5, "clip": 0.1},
}


def _img(size=(8, 6)) -> Image.Image:
    return Image.new("RGB", size, (200, 10, 10))


def _hostile_exif() -> ExifMetadata:
    return ExifMetadata(
        camera_make=PAYLOAD, camera_model=PAYLOAD, timestamp=PAYLOAD,
        software=PAYLOAD, gps_coordinates=PAYLOAD, has_exif=True,
        findings=[f"AI software detected in EXIF: {PAYLOAD}"],
    )


class TestImageToBase64:
    @pytest.mark.parametrize("fmt, mime", [("PNG", "image/png"), ("png", "image/png"), ("JPEG", "image/jpeg")])
    def test_data_uri_mime(self, fmt, mime):
        assert image_to_base64(_img(), fmt).startswith(f"data:{mime};base64,")

    def test_payload_decodes_to_the_same_image(self):
        uri = image_to_base64(_img((5, 4)))
        raw = base64.b64decode(uri.split(",", 1)[1])
        assert Image.open(io.BytesIO(raw)).size == (5, 4)


class TestConfidenceToFloat:
    @pytest.mark.parametrize("label, value", [
        ("HIGH", 90.0), ("high", 90.0), ("MEDIUM", 60.0), ("LOW", 30.0), ("", 50.0), ("???", 50.0),
    ])
    def test_mapping(self, label, value):
        assert _confidence_to_float(label) == value


class TestRecommendationsAndWarnings:
    def test_high_risk_recommends_verification(self):
        recs = _generate_recommendations({"risk_score": 0.6})
        assert any("Do not share" in r for r in recs)

    def test_low_risk_says_no_strong_indicators(self):
        recs = _generate_recommendations({"risk_score": 0.59})
        assert recs[0].startswith("No strong manipulation")

    def test_image_without_face_notes_skipped_analysis(self):
        recs = _generate_recommendations({"media_type": "image", "face_detected": False})
        assert any("No face detected" in r for r in recs)

    def test_video_without_face_has_no_face_note(self):
        recs = _generate_recommendations({"media_type": "video", "face_detected": False})
        assert not any("No face detected" in r for r in recs)

    def test_warns_when_fewer_than_three_models(self):
        assert _generate_warnings({"models_used": 2}) == ["Only 2 model(s) available — results may be less reliable."]

    def test_warns_on_weighted_average_fallback(self):
        warnings = _generate_warnings({"models_used": 5, "fusion_mode": "weighted_avg"})
        assert warnings == ["Learned fusion model not loaded — using fallback weighted averaging."]

    def test_no_warnings_when_healthy(self):
        assert _generate_warnings({"models_used": 5, "fusion_mode": "learned"}) == []


class TestBuildForensicReport:
    def test_copies_scalar_fields(self):
        report = build_forensic_report(RESULT, file_name="a.png")
        assert report.file_name == "a.png"
        assert report.overall_verdict == "AI-GENERATED"
        assert report.overall_confidence == 90.0
        assert (report.risk_score, report.models_used, report.fusion_mode) == (0.9, 4, "learned")

    def test_per_model_verdict_boundary_and_confidence(self):
        scores = build_forensic_report(RESULT).model_results
        assert scores["vit"].verdict == "SUSPICIOUS"
        assert scores["dino"].verdict == "NORMAL"  # exactly 0.5 is not suspicious
        assert scores["clip"].verdict == "NORMAL"
        assert scores["dino"].confidence == 0.0
        assert scores["vit"].confidence == pytest.approx(80.0)

    def test_empty_result_uses_defaults(self):
        report = build_forensic_report({})
        assert report.media_type == "image"
        assert report.model_results == {}
        assert report.overall_confidence == 50.0

    def test_visuals_are_embedded_with_dimensions(self):
        report = build_forensic_report(RESULT, image_pil=_img((8, 6)), gradcam_pil=_img())
        assert report.source_image_base64.startswith("data:image/jpeg;base64,")
        assert report.gradcam_overlay_base64.startswith("data:image/png;base64,")
        assert report.image_dimensions == (8, 6)

    def test_no_visuals_by_default(self):
        report = build_forensic_report(RESULT)
        assert report.source_image_base64 is None and report.gradcam_overlay_base64 is None

    def test_exif_is_attached(self):
        exif = ExifMetadata(camera_make="Canon")
        assert build_forensic_report(RESULT, exif=exif).exif_metadata is exif

    def test_video_fields_only_for_video(self):
        extra = {"total_frames_analyzed": 30, "fake_frames": 12}
        video = build_forensic_report({**RESULT, "media_type": "video", **extra})
        image = build_forensic_report({**RESULT, **extra})
        assert (video.total_frames_analyzed, video.fake_frames) == (30, 12)
        assert (image.total_frames_analyzed, image.fake_frames) == (0, 0)


class TestGenerateHtmlReport:
    def test_renders_template(self):
        report = build_forensic_report(RESULT, file_name="a.png")
        html = generate_html_report(report)
        assert report.report_id in html
        assert "AI-GENERATED" in html

    def test_template_path_escapes_exif(self):
        html = generate_html_report(build_forensic_report(RESULT, exif=_hostile_exif()))
        assert PAYLOAD not in html

    def test_falls_back_to_inline_when_template_missing(self, monkeypatch, tmp_path):
        monkeypatch.setattr(reports, "TEMPLATES_DIR", tmp_path)
        report = build_forensic_report(RESULT)
        html = generate_html_report(report)
        assert "PROOFYX FORENSIC REPORT" in html
        assert report.report_id in html


class TestInlineReport:
    def test_unknown_verdict_uses_uncertain_colors(self):
        report = build_forensic_report({**RESULT, "verdict": "SOMETHING ELSE"})
        assert VERDICT_COLORS["UNCERTAIN"]["border"] in _render_inline_report(report)

    def test_renders_model_rows_and_recommendations(self):
        html = _render_inline_report(build_forensic_report(RESULT))
        assert ">vit<" in html and "90.0%" in html
        assert "Do not share as authentic content" in html

    def test_placeholders_without_images_or_models(self):
        html = _render_inline_report(build_forensic_report({}))
        assert "No source image" in html
        assert "No heatmap available" in html
        assert "No model data" in html

    def test_exif_section_lists_present_fields_only(self):
        exif = ExifMetadata(camera_make="Canon", camera_model="R5", software="GIMP")
        html = _render_inline_report(build_forensic_report(RESULT, exif=exif))
        assert "Canon R5" in html and "GIMP" in html
        assert "Timestamp" not in html and "GPS" not in html

    def test_exif_values_and_findings_are_escaped(self):
        html = _render_inline_report(build_forensic_report(RESULT, exif=_hostile_exif()))
        assert PAYLOAD not in html
        assert "&lt;script&gt;" in html


class TestGeneratePdfReport:
    def test_falls_back_to_html_without_weasyprint(self, monkeypatch, tmp_path):
        monkeypatch.setitem(sys.modules, "weasyprint", None)  # forces ImportError
        out = generate_pdf_report(build_forensic_report(RESULT), str(tmp_path / "r.pdf"))
        assert out == str(tmp_path / "r.html")
        assert "PROOFYX" in (tmp_path / "r.html").read_text(encoding="utf-8").upper()

    def test_writes_pdf_when_weasyprint_available(self, monkeypatch, tmp_path):
        class FakeHTML:
            def __init__(self, string):
                self.string = string

            def write_pdf(self, path):
                open(path, "wb").write(b"%PDF-fake")

        monkeypatch.setitem(sys.modules, "weasyprint", types.SimpleNamespace(HTML=FakeHTML))
        out = generate_pdf_report(build_forensic_report(RESULT), str(tmp_path / "r.pdf"))
        assert out == str(tmp_path / "r.pdf")
        assert (tmp_path / "r.pdf").read_bytes() == b"%PDF-fake"
