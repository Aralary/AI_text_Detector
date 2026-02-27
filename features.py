import re
import torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

# Автоматически выбираем GPU если доступна
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_gpt2(model_name: str = "gpt2"):
    tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()
    model.to(DEVICE)  # <-- переносим модель на GPU
    print(f"GPT-2 загружен на: {DEVICE}")
    return model, tokenizer


def compute_perplexity(text: str, model, tokenizer,
                       max_length: int = 512) -> float:
    encodings = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length
    )
    input_ids = encodings.input_ids.to(DEVICE)
    if input_ids.shape[1] < 2:
        return 10000.0  # заглушка вместо inf
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss
    ppl = torch.exp(loss).item()
    # clamp: убираем взрывные значения
    return min(ppl, 10000.0)


def split_sentences(text: str) -> list:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if len(s.strip()) > 0]


def compute_ttr(text: str) -> float:
    tokens = text.lower().split()
    if len(tokens) == 0:
        return 0.0
    return len(set(tokens)) / len(tokens)


def compute_avg_word_length(text: str) -> float:
    words = re.findall(r'\b\w+\b', text)
    if len(words) == 0:
        return 0.0
    return np.mean([len(w) for w in words])


def compute_sentence_features(text: str) -> dict:
    sentences = split_sentences(text)
    if len(sentences) == 0:
        return {"avg_sent_len": 0.0, "std_sent_len": 0.0, "sent_count": 0}
    lengths = [len(s.split()) for s in sentences]
    return {
        "avg_sent_len": np.mean(lengths),
        "std_sent_len": np.std(lengths),
        "sent_count": len(sentences)
    }


def extract_features(text: str, model, tokenizer) -> np.ndarray:
    ppl = compute_perplexity(text, model, tokenizer)
    ttr = compute_ttr(text)
    avg_word_len = compute_avg_word_length(text)
    sent_feats = compute_sentence_features(text)

    features = np.array([
        ppl,
        ttr,
        avg_word_len,
        sent_feats["avg_sent_len"],
        sent_feats["std_sent_len"],
        sent_feats["sent_count"]
    ], dtype=np.float64)

    # Заменяем inf и nan на безопасные значения
    features = np.nan_to_num(features, nan=0.0, posinf=10000.0, neginf=0.0)
    return features
