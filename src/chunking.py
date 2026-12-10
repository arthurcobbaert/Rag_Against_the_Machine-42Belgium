from pathlib import Path
from src.models import Chunk, ChunkList
from tqdm import tqdm
import os



class Chunker():
    def __init__(self, max_chunk_size: int):
        self.max_chunk_size = max_chunk_size

    def filter_files(self, root_data_path: Path) -> list[Path]:
        list_paths: list[Path] = []

        files = root_data_path.rglob("*")
        for i in files:
            if str(i).endswith((".md", ".py", ".txt")) and i.is_file():
                list_paths.append(Path(i))
        return list_paths

    def chunk_files(self, valid_files: list[Path]) -> None:
        result_chunked_list = []

        for i in tqdm(valid_files, desc="Chunking files", unit="file"):
            try:
                with open(i, 'r', encoding="utf-8") as f:
                    file_size = os.path.getsize(i)
                    if file_size == 0:
                        tqdm.write(f"WARNING: Was not able to validate file in path '{i}'")
                        continue
                result_chunked_list.extend(self.chunk(i))
            except Exception as e:
                tqdm.write(f"WARNING: Was not able to validate file in path '{i}'.")
                continue
        return result_chunked_list

    def chunk(self, file: Path) -> None:
        res = []

        if str(file).endswith(".md"):
            res = self.md_chunker(file)
        elif str(file).endswith(".py"):
            res = self.md_chunker(file)
        return res

    def md_chunker(self, file_path: Path) -> None:
        title: str = ""
        file_text: str = ""
        first_index: int = 0
        chunk_list = []

        with open(file_path, 'r', encoding="utf-8") as f:
            file_text = f.read()
            for i in range(len(file_text) + 1):
                if i < self.max_chunk_size + first_index and i != len(file_text):
                    continue
                last_char = min(first_index + self.max_chunk_size, len(file_text))
                part = Chunk(
                    file_path=str(file_path),
                    first_character_index=first_index,
                    last_character_index=last_char,
                    text=file_text[first_index:last_char],
                    title="a",
                    subtopic="b")
                chunk_list.append(part)
                first_index = i
        return chunk_list
