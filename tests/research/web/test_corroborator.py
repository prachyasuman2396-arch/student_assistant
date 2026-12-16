from app.research.web.corroborator import WebCorroborator
from app.research.web.schemas import StoredEvidenceCard


def _card(cid: str, domain: str, claim: str) -> StoredEvidenceCard:
    return StoredEvidenceCard(
        card_id=cid,
        claim=claim,
        supporting_quote=claim[:100],
        source_url=f"https://{domain}/doc",
        source_domain=domain,
        source_publisher=domain,
    )


async def test_corroborator_marks_true_across_two_distinct_domains():
    corr = WebCorroborator()
    c1 = _card("c1", "ada.org", "ADA recommends 5000 ppm prescription fluoride toothpaste for high caries risk.")
    c2 = _card("c2", "nih.gov", "ADA recommends 5000 ppm prescription fluoride toothpaste for high caries risk.")
    out = await corr.corroborate([c1, c2])

    assert out[0].corroborated is True
    assert out[1].corroborated is True
    assert out[0].corroborated_with == ["c2"]
    assert out[1].corroborated_with == ["c1"]


async def test_corroborator_marks_false_when_same_domain():
    corr = WebCorroborator()
    c1 = _card("c1", "ada.org", "ADA recommends 5000 ppm prescription fluoride toothpaste.")
    c2 = _card("c2", "ada.org", "ADA recommends 5000 ppm prescription fluoride toothpaste.")
    out = await corr.corroborate([c1, c2])

    assert out[0].corroborated is False
    assert out[1].corroborated is False


async def test_corroborator_marks_false_for_single_unique_card():
    corr = WebCorroborator()
    c1 = _card("c1", "fda.gov", "FDA approved silver diamine fluoride for dentinal hypersensitivity.")
    out = await corr.corroborate([c1])

    assert out[0].corroborated is False
    assert out[0].corroborated_with == []
