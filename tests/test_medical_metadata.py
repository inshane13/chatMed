"""Tests for medical-genre section classification and PHI redaction."""

from types import SimpleNamespace

import pytest

from rag_engine import (
    CHUNK_TYPE_TABLE,
    CHUNK_TYPE_TEXT,
    SECTION_ABSTRACT,
    SECTION_BODY_CONTENT,
    SECTION_DIAGNOSIS,
    SECTION_DISCLAIMER,
    SECTION_LAB_RESULTS,
    SECTION_METHODS,
    SECTION_RESULTS,
    SECTION_TAIL_REFERENCE,
    SECTION_TREATMENT_DOSAGE,
    Ingestor,
    RAGConfig,
    redact_phi,
)


def _node(text, dl_label=None):
    metadata = {}
    if dl_label:
        metadata["dl_meta"] = {"label": dl_label}
    return SimpleNamespace(text=text, metadata=metadata, node_id="n1")


@pytest.fixture
def ingestor(config):
    return Ingestor(config)


# --- Section classification ---------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("Abstract\nWe studied 200 patients.", SECTION_ABSTRACT),
        ("Methods: a double-blind RCT was performed.", SECTION_METHODS),
        ("Materials and methods were approved by the board.", SECTION_METHODS),
        ("Results showed significant improvement.", SECTION_RESULTS),
        ("Laboratory results are shown in table 2.", SECTION_LAB_RESULTS),
        ("Diagnosis: stage III carcinoma.", SECTION_DIAGNOSIS),
        ("Treatment plan included cisplatin 75 mg/m2.", SECTION_TREATMENT_DOSAGE),
        ("Disclaimer: content is for research use only.", SECTION_DISCLAIMER),
        ("The treatment of choice remains surgery.", SECTION_BODY_CONTENT),
        ("Patients were enrolled between 2019 and 2021.", SECTION_BODY_CONTENT),
    ],
)
def test_classify_medical_sections(ingestor, text, expected):
    assert ingestor._classify_section(_node(text)) == expected


def test_classify_tail_reference_still_wins(ingestor):
    node = _node("References\n[1] Smith et al., journal...")
    assert ingestor._classify_section(node) == SECTION_TAIL_REFERENCE


def test_classify_native_table_label(ingestor):
    node = _node("Adverse events", dl_label="table")
    # Table label maps to chunk_type; section stays body_content unless markers say otherwise
    assert ingestor._chunk_type(node) == CHUNK_TYPE_TABLE


def test_chunk_type_defaults_to_text(ingestor):
    assert ingestor._chunk_type(_node("plain paragraph")) == CHUNK_TYPE_TEXT


# --- PHI redaction --------------------------------------------------------------

def test_redact_phi_ssn():
    text = "Patient SSN: 123-45-6789 was recorded."
    redacted = redact_phi(text)
    assert "[REDACTED-SSN]" in redacted
    assert "123-45-6789" not in redacted


def test_redact_phi_phone():
    redacted = redact_phi("Contact the patient at 555-123-4567.")
    assert "[REDACTED-PHONE]" in redacted
    assert "555-123-4567" not in redacted


def test_redact_phi_mrn():
    redacted = redact_phi("MRN: A1234567 confirmed.")
    assert "[REDACTED-MRN]" in redacted
    assert "A1234567" not in redacted


def test_redact_phi_dob():
    redacted = redact_phi("DOB: 01/02/1980 as stated.")
    assert "[REDACTED-DOB]" in redacted
    assert "01/02/1980" not in redacted


def test_redact_phi_leaves_clean_text_untouched():
    text = "The cohort included 200 adults with type 2 diabetes."
    assert redact_phi(text) == text


def test_redact_phi_handles_empty_string():
    assert redact_phi("") == ""


# --- Config ----------------------------------------------------------------------

def test_config_medical_defaults(config):
    assert config.safety_router is True
    assert config.phi_redaction is False
    assert config.router_mode == "hybrid"
    assert config.default_doc_type == "general"
    assert config.summarize_top_k > 0
    assert "not medical advice" in config.disclaimer_text


def test_config_rejects_invalid_router_mode():
    with pytest.raises(ValueError):
        RAGConfig(router_mode="bogus")
