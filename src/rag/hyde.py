from transformers import pipeline


class HyDEGenerator:
    def __init__(self, model_name="google/flan-t5-small"):
        """
        Lightweight model for generating hypothetical documents.
        """
        self.generator = pipeline(
            "text2text-generation",
            model=model_name,
            max_length=200
        )

    def generate(self, query):
        prompt = (
            "Write a concise, factual paragraph that answers the following question:\n\n"
            f"{query}"
        )

        response = self.generator(prompt)
        return response[0]["generated_text"]
