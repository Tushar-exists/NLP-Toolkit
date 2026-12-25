import tools


def fake(monkeypatch, result):
    calls = []

    def model(*args, **options):
        calls.append((args, options))
        return result

    monkeypatch.setattr(tools, "load", lambda task, name: model)
    return calls


def test_translate_uses_the_model_code(monkeypatch):
    calls = fake(monkeypatch, [{"translation_text": "नमस्ते"}])
    assert tools.translate("hello", "Hindi") == "नमस्ते"
    assert calls[0][1]["tgt_lang"] == "hin_Deva"


def test_every_language_is_one_the_model_knows():
    from transformers.models.nllb.tokenization_nllb import FAIRSEQ_LANGUAGE_CODES

    assert set(tools.LANGUAGES.values()) <= set(FAIRSEQ_LANGUAGE_CODES)


def test_unsure_answers_are_not_shown(monkeypatch, tmp_path):
    file = tmp_path / "a.txt"
    file.write_text("Delhi is a city.")
    fake(monkeypatch, {"score": 0.1, "answer": "Delhi"})
    assert "couldn't find" in tools.answer(str(file), "What is Delhi?")
    fake(monkeypatch, {"score": 0.9, "answer": "a city"})
    assert tools.answer(str(file), "What is Delhi?") == "a city"


def test_empty_input_never_loads_a_model(monkeypatch):
    monkeypatch.setattr(tools, "load", None)
    assert tools.summarise(" ") == ""
    assert tools.translate("", "Hindi") == ""
    assert "Add a" in tools.answer(None, "")
