from transformers import AutoTokenizer, AutoModelForCausalLM
from src.models import Chunk

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 512

SYSTEM_PROMPT = (
    "You are an assistant that answers questions about the vLLM project "
    "(its documentation and source code).\n"
    "Rules:\n"
    "- Answer ONLY with information found in the context sources given by "
    "the user. Do not use outside knowledge.\n"
    "- If the context does not contain the answer, reply exactly: "
    "\"I could not find the answer in the provided context.\"\n"
    "- Be concise and precise: a few sentences, quoting exact names, "
    "parameters, commands or values from the context.\n"
    "- When useful, mention the file path of the source you used."
)


class Answer():
    def __init__(self) -> None:
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype="auto",
            device_map="auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def format_context(self, chunked_data: list[Chunk]) -> str:
        """Turn the chunks into plain, clearly separated text sources."""
        sources = []
        for number, chunk in enumerate(chunked_data, start=1):
            sources.append(
                f"[Source {number}] {chunk.file_path}\n"
                f"{chunk.text.strip()}"
            )
        return "\n\n---\n\n".join(sources)

    def single_query(self, query: str, chunked_data: list[Chunk]) -> str:
        context = self.format_context(chunked_data)
        user_prompt = (
            "Context:\n\n"
            f"{context}\n\n"
            "---\n\n"
            "Using only the context above, answer this question:\n"
            f"{query.strip()}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        model_inputs = self.tokenizer(
            [text], return_tensors="pt").to(self.model.device)
        generated_ids = self.model.generate(
            **model_inputs, max_new_tokens=MAX_NEW_TOKENS)
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
        content = self.tokenizer.decode(
            output_ids, skip_special_tokens=True).strip()

        return content
