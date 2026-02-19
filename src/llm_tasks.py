import pandas as pd
import torch
from pathlib import Path
from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering
import evaluate 

# ------------------------
# Paths
# ------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
CAR_REVIEWS_PATH = BASE_DIR / "data" / "car_reviews.csv"
REF_TRANSLATIONS_PATH = BASE_DIR / "data" / "reference_translations.txt"

def load_data():
    df = pd.read_csv(CAR_REVIEWS_PATH, delimiter=';')
    reviews = df['Review'].tolist()
    real_labels = df['Class'].tolist()
    return reviews, real_labels

def run_sentiment_and_metrics(reviews, real_labels):
    classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

    predicted_labels =classifier(reviews)

    references = [1 if label == "POSITIVE" else 0 for label in real_labels]
    predictions = [1 if pred['label'] == "POSITIVE" else 0 for pred in predicted_labels]

    accuracy = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    accuracy_result = accuracy.compute(references=references, predictions=predictions)
    f1_result = f1.compute(references=references, predictions=predictions)
    return predicted_labels, predictions, accuracy_result, f1_result

def run_translation_bleu(reviews):
    #extract first two sentences  of first review
    first_review = reviews[0]
    sentences =first_review.split('.')
    first_two_sentences = '.'.join(sentences[:2]) + '.'

    translator = pipeline("translation_en_to_fr", model="Helsinki-NLP/opus-mt-en-fr")
    translated_review = translator(first_two_sentences, max_length=60)[0]["translation_text"]

    with open(REF_TRANSLATIONS_PATH, "r", encoding="utf-8") as f:
        references = [line.strip() for line in f.readlines()]

    bleu = evaluate.load("bleu")
    bleu_score = bleu.compute(predictions=[translated_review], references=[references])["bleu"]

    return translated_review, bleu_score

def run_qa(reviews):
    context = reviews[1]
    question = "What did he like about the brand?"

    model_ckp = "deepset/minilm-uncased-squad2"
    tokenizer = AutoTokenizer.from_pretrained(model_ckp)
    model = AutoModelForQuestionAnswering.from_pretrained(model_ckp)

    inputs = tokenizer(question, context, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    start_idx = torch.argmax(outputs.start_logits)
    end_idx = torch.argmax(outputs.end_logits) + 1
    answer_ids = inputs["input_ids"][0][start_idx:end_idx]
    answer = tokenizer.decode(answer_ids, skip_special_tokens=True)

    return question, context, answer
def run_summary(reviews):
    text_to_summarize = reviews[-1]
    summarizer = pipeline("summarization", model="cnicu/t5-small-booksum")
    outputs = summarizer(text_to_summarize, max_length=55)
    summarized_text = outputs[0]["summary_text"]
    return summarized_text


def run_all():
    reviews, real_labels = load_data()

    predicted_labels, predictions, accuracy_result, f1_result = run_sentiment_and_metrics(
        reviews, real_labels
    )

    translated_review, bleu_score = run_translation_bleu(reviews)

    question, context, answer = run_qa(reviews)

    summarized_text = run_summary(reviews)

    return {
        "accuracy_result": accuracy_result,
        "f1_result": f1_result,
        "translated_review": translated_review,
        "bleu_score": bleu_score,
        "qa_question": question,
        "qa_answer": answer,
        "summarized_text": summarized_text
    }








