"""Tests for core/cybercrime_risk.py — heuristic fraud advisory layer."""

from __future__ import annotations

from core.cybercrime_risk import (
    AUDIO_VOICE_CLONE_THRESHOLD,
    DISCLAIMER,
    IMAGE_IDENTITY_FRAUD_THRESHOLD,
    VIDEO_IMPERSONATION_THRESHOLD,
    CybercrimeCategory,
    assess_audio_cybercrime_risk,
    assess_image_cybercrime_risk,
    assess_video_cybercrime_risk,
)


def _assert_none(result: dict) -> None:
    assert result["category"] == CybercrimeCategory.NONE.value
    assert result["signals"] == []
    assert result["advisory"] == ""
    assert result["disclaimer"] == DISCLAIMER


class TestAudio:
    def test_below_threshold_is_none(self):
        _assert_none(assess_audio_cybercrime_risk(AUDIO_VOICE_CLONE_THRESHOLD - 0.01))

    def test_at_threshold_flags_voice_clone(self):
        result = assess_audio_cybercrime_risk(AUDIO_VOICE_CLONE_THRESHOLD)
        assert result["category"] == CybercrimeCategory.VOICE_CLONE_FRAUD.value
        assert result["disclaimer"] == DISCLAIMER

    def test_first_signal_reports_confidence_percent(self):
        result = assess_audio_cybercrime_risk(0.87)
        assert result["signals"][0] == "AI voice synthesis detected with 87% confidence"

    def test_benign_evidence_is_filtered_out(self):
        result = assess_audio_cybercrime_risk(
            0.9, evidence=["no significant spectral artifacts", "pitch jitter"],
        )
        assert result["signals"][1:] == ["pitch jitter"]

    def test_none_result_is_not_shared_between_calls(self):
        first = assess_audio_cybercrime_risk(0.0)
        first["signals"].append("mutated")
        _assert_none(assess_audio_cybercrime_risk(0.0))


class TestImage:
    def _flag(self, **overrides):
        args = {
            "risk_score": IMAGE_IDENTITY_FRAUD_THRESHOLD,
            "face_detected": True,
            "exif_suspicious": True,
            "exif_findings": ["no camera metadata"],
        }
        return assess_image_cybercrime_risk(**{**args, **overrides})

    def test_all_conditions_met_flags_synthetic_identity(self):
        result = self._flag()
        assert result["category"] == CybercrimeCategory.SYNTHETIC_IDENTITY.value
        assert result["signals"][-1] == "no camera metadata"

    def test_below_threshold_is_none(self):
        _assert_none(self._flag(risk_score=IMAGE_IDENTITY_FRAUD_THRESHOLD - 0.01))

    def test_no_face_is_none(self):
        _assert_none(self._flag(face_detected=False))

    def test_clean_exif_is_none(self):
        _assert_none(self._flag(exif_suspicious=False))

    def test_missing_findings_still_flags(self):
        result = self._flag(exif_findings=None)
        assert len(result["signals"]) == 1


class TestVideo:
    def _flag(self, **overrides):
        args = {
            "risk_score": VIDEO_IMPERSONATION_THRESHOLD,
            "faces_detected_in_frames": 5,
            "significant_jumps": 2,
            "score_variance": 0.0,
        }
        return assess_video_cybercrime_risk(**{**args, **overrides})

    def test_jumps_flag_impersonation_with_splice_signal(self):
        result = self._flag()
        assert result["category"] == CybercrimeCategory.IMPERSONATION_VIDEO.value
        assert any("2 abrupt score jump(s)" in s for s in result["signals"])

    def test_variance_alone_is_a_splice_signal(self):
        result = self._flag(significant_jumps=0, score_variance=0.05)
        assert result["category"] == CybercrimeCategory.IMPERSONATION_VIDEO.value
        assert any("temporal instability" in s for s in result["signals"])

    def test_variance_at_cutoff_is_not_a_splice_signal(self):
        _assert_none(self._flag(significant_jumps=0, score_variance=0.02))

    def test_below_threshold_is_none(self):
        _assert_none(self._flag(risk_score=VIDEO_IMPERSONATION_THRESHOLD - 0.01))

    def test_no_faces_is_none(self):
        _assert_none(self._flag(faces_detected_in_frames=0))
