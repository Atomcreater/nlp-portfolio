"""Serve the saved BERT-tiny checkpoint for English sentiment classification."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, StringConstraints
import torch
from transformers import BertForSequenceClassification, BertTokenizerFast

MODEL_DIR = Path(__file__).resolve().parent / "results" / "model"
MODEL_ID = "bert-tiny-sst2"
MAX_TOKENS = 64
MAX_CHARACTERS = 2000


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(2)
    app.state.tokenizer = BertTokenizerFast.from_pretrained(MODEL_DIR, local_files_only=True)
    app.state.model = BertForSequenceClassification.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True,
    ).eval()
    yield


class Review(BaseModel):
    text: Annotated[str, StringConstraints(
        strict=True, strip_whitespace=True, min_length=1, max_length=MAX_CHARACTERS,
    )]


class Prediction(BaseModel):
    model: str
    label: Literal["POSITIVE", "NEGATIVE"]
    confidence: float


app = FastAPI(
    title="BERT-tiny Sentiment API",
    summary="Тональность англоязычных отзывов",
    description="Локальный инференс модели, дообученной на SST-2. Confidence — вероятность выбранного класса по softmax.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", summary="Готовность модели")
def health():
    return {"status": "ready", "model": MODEL_ID}


@app.post("/predict", response_model=Prediction, summary="Определить тональность")
def predict(review: Review, request: Request):
    inputs = request.app.state.tokenizer(review.text, return_tensors="pt", truncation=False)
    if inputs["input_ids"].shape[-1] > MAX_TOKENS:
        raise HTTPException(422, f"Максимум {MAX_TOKENS} токена с учётом служебных токенов.")
    model = request.app.state.model
    with torch.inference_mode():
        scores = model(**inputs).logits.softmax(dim=-1)[0]
        index = int(scores.argmax().item())
    return Prediction(model=MODEL_ID, label=model.config.id2label[index], confidence=scores[index].item())
