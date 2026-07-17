from app.rag.knowledge_base import load_knowledge_base

def test_knowledge_base_loads_bilingual_chunks():
    chunks = load_knowledge_base("data/knowledge_base/players_kb.json")

    assert len(chunks) > 0
    langs = {c.lang for c in chunks}
    assert langs == {"en", "fa"}

    taremi_en = [c for c in chunks if c.player_id == "mehdi_taremi" and c.lang == "en"]
    assert len(taremi_en) == 1
    assert "Taremi" in taremi_en[0].text

    taremi_fa = [c for c in chunks if c.player_id == "mehdi_taremi" and c.lang == "fa"]
    assert len(taremi_fa) == 1
    assert "طارمی" in taremi_fa[0].text
