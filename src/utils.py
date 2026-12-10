from pathlib import Path
from src.models import ChunkList, Chunk
import json
from tqdm import tqdm


def load_chunks(path: Path) -> ChunkList | None:
    """Load and validate the chunks written by `index`."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        chunks = [
            Chunk.model_validate(i)
            for i in tqdm(raw["chunks"], desc="Loading chunks",
                          unit="chunk")
        ]
        chunk_list = ChunkList(chunks=chunks)
    except (OSError, ValueError, KeyError, TypeError):
        print(f"WARNING: No valid index found at '{path}'.\n"
              "Run the `index` command first.\n"
              "Ending current process...")
        return None
    if not chunk_list.chunks:
        print(f"WARNING: The index at '{path}' is empty.\n"
              "Ending current process...")
        return None
    return chunk_list

def tokenizer(chunk_list: ChunkList) -> list[dict[str, int]]:
    tf_list: list[dict[str, int]] = []
    idf_list: list[dict[str, int]] = []

    for chunk in tqdm(chunk_list.chunks, desc="Extracting info for BM25..."):
        empty: dict[str, int] = {}
        splitted_text = chunk.text.lower().split()
        for i in splitted_text:
            if not i.isalpha():
                continue
            if i not in empty:
                empty[i] = 1
            else:
                empty[i] += 1
        tf_list.append(empty)
    return tf_list










