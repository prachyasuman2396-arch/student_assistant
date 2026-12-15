"""Uploads are checked before queueing; paid vision calls are capped per document."""
import pymupdf
import pytest
from fastapi import HTTPException

from app.core.config import settings
from app.documents.extractors import apply_vision_budget
from app.documents.ingestion_service import IngestionService
from app.documents.triage import PageTriage


def pdf_bytes(pages=1, password=None):
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((50, 50), f"page {i + 1}")
    kwargs = {}
    if password:
        kwargs = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "owner_pw": password, "user_pw": password}
    data = doc.tobytes(**kwargs)
    doc.close()
    return data


def test_page_count_cap(monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_PAGES", 3)
    assert IngestionService.validate_pdf_structure(pdf_bytes(3)) == 3
    with pytest.raises(HTTPException) as exc:
        IngestionService.validate_pdf_structure(pdf_bytes(4))
    assert exc.value.status_code == 413


def test_encrypted_pdf_rejected():
    with pytest.raises(HTTPException) as exc:
        IngestionService.validate_pdf_structure(pdf_bytes(1, password="s3cret-pass"))
    assert exc.value.status_code == 400 and "Password" in exc.value.detail


def test_corrupt_pdf_rejected():
    with pytest.raises(HTTPException) as exc:
        IngestionService.validate_pdf_structure(b"%PDF-1.7\nnot really a pdf")
    assert exc.value.status_code == 400


def page(n, extractor, images=0):
    return PageTriage(
        page_number=n, word_count=10, char_count=50, table_count=0, image_count=images,
        image_coverage_pct=50.0 if images else 0.0, text_coverage_pct=50.0,
        suggested_extractor=extractor, image_bboxes=[(0, 0, 10, 10)] * images,
    )


def test_vision_budget_downgrades_pages_past_the_cap():
    pages = [page(1, "gemini"), page(2, "pymupdf"), page(3, "mixed", images=2),
             page(4, "gemini"), page(5, "mixed", images=1)]
    out, downgraded = apply_vision_budget(pages, max_vision_pages=2)

    assert downgraded == 2
    assert [p.suggested_extractor for p in out] == ["gemini", "pymupdf", "mixed", "pymupdf", "mixed"]
    assert out[2].image_count == 2           # within budget, untouched
    assert out[4].image_count == 0 and out[4].image_bboxes == []
    vision_pages = [p for p in out if p.suggested_extractor == "gemini" or p.image_count]
    assert len(vision_pages) == 2
