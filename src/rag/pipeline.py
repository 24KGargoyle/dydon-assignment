from transformers import pipeline


class AnswerGenerator:
    def __init__(self, model_name="google/flan-t5-small"):
        self.generator = pipeline(
            "text2text-generation",
            model=model_name,
            max_length=200
        )

    def generate_answer(self, query, retrieved_chunks):
        context = "\n".join(
            [f"(Page {c['page']}) {c['text'][:300]}" for c in retrieved_chunks]
        )

        prompt = (
            "Answer the question using only the context below.\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{query}\n\n"
            "Answer:"
        )

        result = self.generator(prompt)
        return result[0]["generated_text"]
