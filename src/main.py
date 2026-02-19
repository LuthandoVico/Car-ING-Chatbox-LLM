from llm_tasks import run_all

if __name__ == "__main__":
    results = run_all()

    print("\n--- Sentiment Metrics ---")
    print("Accuracy:", results["accuracy_result"])
    print("F1:", results["f1_result"])

    print("\n--- Translation (EN → ES) ---")
    print(results["translated_review"])
    print("BLEU Score:", results["bleu_score"])

    print("\n--- QA ---")
    print("Question:", results["qa_question"])
    print("Answer:", results["qa_answer"])

    print("\n--- Summary ---")
    print(results["summarized_text"])
