"""Tests for core/cyber_complaint.py — cybercrime.gov.in filing worksheet."""

from __future__ import annotations

import re
import sys
import types

import pytest

from core.cyber_complaint import (
    INCIDENT_LEGAL_MAPPINGS,
    LEGAL_REFERENCES,
    LEGAL_REFERENCES_BY_KEY,
    build_complaint_html,
    generate_complaint_document,
    get_legal_references_for_incident,
)

ANALYSIS = {
    "verdict": "AI_GENERATED",
    "risk_percent": 91.25,
    "confidence": "HIGH",
    "media_type": "video",
    "timestamp": "2026-01-02 03:04",
    "explanation": "Strong frequency artifacts.",
    "model_scores": {"vit": 0.9, "efficientnet": 0.5},
}
COMPLAINANT = {"name": "Asha", "phone": "9999999999", "email": "a@b.in", "address": "1 Main St\nChennai"}


class TestLegalReferences:
    @pytest.mark.parametrize("incident_type", INCIDENT_LEGAL_MAPPINGS)
    def test_every_mapped_provision_exists(self, incident_type):
        refs = get_legal_references_for_incident(incident_type)
        expected = INCIDENT_LEGAL_MAPPINGS[incident_type]["provisions"]
        assert refs == [LEGAL_REFERENCES_BY_KEY[k] for k in expected]

    @pytest.mark.parametrize("incident_type", ["general", "nonsense", "", None])
    def test_unknown_or_empty_returns_all_references(self, incident_type):
        assert get_legal_references_for_incident(incident_type) == LEGAL_REFERENCES

    def test_lookup_ignores_case_and_whitespace(self):
        assert get_legal_references_for_incident("  Voice_Fraud ") == get_legal_references_for_incident("voice_fraud")

    def test_every_track_is_a_known_portal_track(self):
        tracks = {m["track"] for m in INCIDENT_LEGAL_MAPPINGS.values()}
        assert tracks <= {"Report Cyber Crime related to Women/Child", "Report Other Cyber Crime"}


class TestBuildComplaintHtml:
    def test_reference_id_format_and_uniqueness(self):
        first = build_complaint_html(ANALYSIS, COMPLAINANT)
        second = build_complaint_html(ANALYSIS, COMPLAINANT)
        ids = [re.search(r"PXC-[0-9A-F]{10}", d).group(0) for d in (first, second)]
        assert ids[0] != ids[1]

    def test_renders_analysis_fields(self):
        doc = build_complaint_html(ANALYSIS, COMPLAINANT, file_name="clip.mp4")
        assert "AI_GENERATED" in doc
        assert "91.2%" in doc or "91.3%" in doc
        assert "clip.mp4" in doc
        assert "Video" in doc
        assert "Strong frequency artifacts." in doc

    def test_user_input_is_html_escaped(self):
        doc = build_complaint_html(
            ANALYSIS,
            {**COMPLAINANT, "name": "<script>alert(1)</script>", "incident_description": "<img onerror=x>"},
            file_name='"><b>x</b>',
        )
        assert "<script>alert(1)</script>" not in doc
        assert "<img onerror=x>" not in doc
        assert "&lt;script&gt;" in doc

    def test_address_newlines_become_line_breaks(self):
        assert "1 Main St<br>Chennai" in build_complaint_html(ANALYSIS, COMPLAINANT)

    def test_model_scores_listed_as_percentages(self):
        doc = build_complaint_html(ANALYSIS, COMPLAINANT)
        assert "<td>vit</td><td>90.0%</td>" in doc
        assert "<td>efficientnet</td><td>50.0%</td>" in doc

    @pytest.mark.parametrize("scores", [{}, None])
    def test_missing_model_scores_show_placeholder(self, scores):
        doc = build_complaint_html({**ANALYSIS, "model_scores": scores}, COMPLAINANT)
        assert "No per-model breakdown available" in doc

    def test_risk_percent_falls_back_to_risk_score(self):
        analysis = {"verdict": "LIKELY_REAL", "risk_score": 0.25}
        assert "25.0%" in build_complaint_html(analysis, COMPLAINANT)

    def test_empty_analysis_uses_defaults(self):
        doc = build_complaint_html({}, {})
        assert "UNKNOWN" in doc
        assert "0.0%" in doc
        assert "Not recorded" in doc

    def test_blank_incident_description_shows_prompt(self):
        assert "[Describe where and how you encountered" in build_complaint_html(ANALYSIS, COMPLAINANT)

    def test_incident_type_selects_provisions(self):
        doc = build_complaint_html(ANALYSIS, {**COMPLAINANT, "incident_type": "forged_document"})
        assert "Section 336(3)" in doc
        assert "Section 356" not in doc

    def test_id_proof_attached_embeds_image(self):
        proof = {"data_uri": "data:image/png;base64,AAAA", "filename": "aadhaar.png"}
        doc = build_complaint_html(ANALYSIS, COMPLAINANT, id_proof=proof)
        assert 'src="data:image/png;base64,AAAA"' in doc
        assert "aadhaar.png" in doc
        assert "not attached" not in doc

    @pytest.mark.parametrize("proof", [None, {}, {"filename": "x.png"}])
    def test_id_proof_missing_shows_warning(self, proof):
        assert "not attached" in build_complaint_html(ANALYSIS, COMPLAINANT, id_proof=proof)


class TestGenerateComplaintDocument:
    def test_falls_back_to_html_without_weasyprint(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "weasyprint", None)  # forces ImportError
        content, mime, filename = generate_complaint_document(ANALYSIS, COMPLAINANT)
        assert (mime, filename) == ("text/html", "cyber_complaint.html")
        assert content.startswith(b"<!doctype html>")

    def test_returns_pdf_when_weasyprint_available(self, monkeypatch):
        class FakeHTML:
            def __init__(self, string):
                self.string = string

            def write_pdf(self):
                return b"%PDF-fake"

        monkeypatch.setitem(sys.modules, "weasyprint", types.SimpleNamespace(HTML=FakeHTML))
        content, mime, filename = generate_complaint_document(ANALYSIS, COMPLAINANT)
        assert (content, mime, filename) == (b"%PDF-fake", "application/pdf", "cyber_complaint.pdf")
