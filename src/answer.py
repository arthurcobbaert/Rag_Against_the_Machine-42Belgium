from transformers import 



MODEL_NAME = "Qwen/Qwen3-0.6B"

class Answer():
    def __init__(self, query: str, k: int):
        self.query = query
        self.k = k
        self.model = MODEL_NAME
