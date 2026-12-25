import json
from functools import cache
from pathlib import Path

LANGUAGES = json.loads(Path(__file__).with_name("languages.json").read_text(encoding="utf-8"))
MIN_CONFIDENCE = 0.2


@cache
def load(task: str, model: str):
    import torch
    from transformers import pipeline

    on_gpu = torch.cuda.is_available()
    return pipeline(
        task,
        model=model,
        device=0 if on_gpu else -1,
        torch_dtype=torch.float16 if on_gpu else torch.float32,
    )


def summarise(text: str) -> str:
    if not text.strip():
        return ""
    model = load("summarization", "t5-base")
    return model(text, min_length=30, max_length=120, truncation=True)[0]["summary_text"]


def translate(text: str, language: str) -> str:
    if not text.strip() or not language:
        return ""
    model = load("translation", "facebook/nllb-200-distilled-600M")
    result = model(text, src_lang="eng_Latn", tgt_lang=LANGUAGES[language], max_length=512)
    return result[0]["translation_text"]


def answer(path: str, question: str) -> str:
    if not path or not question.strip():
        return "Add a .txt file and a question."
    context = Path(path).read_text(encoding="utf-8", errors="replace")
    if not context.strip():
        return "That file is empty."
    model = load("question-answering", "distilbert-base-uncased-distilled-squad")
    result = model(question=question, context=context)
    if result["score"] < MIN_CONFIDENCE:
        return "I couldn't find a confident answer in this file."
    return result["answer"]
