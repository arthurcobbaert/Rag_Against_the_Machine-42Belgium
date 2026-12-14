from src.chunking import Chunker
from src.utils import load_chunks
from src.bm25 import BM25
from src.models import Chunk, ChunkList
from src.answer import Answer
from pathlib import Path
from tqdm import tqdm
import json
import os

DFAULT_CHUNK_SIZE = 2000
DEFAULT_RAW_DIR = "data/raw"
DATA_INGESTED_PATH = "data/processed/chunkings.json"
DEFAULT_K = 10


class Cli():
    def __init__(self):
        self.top_chunks = []

    def index(self, max_chunk_size: int = DFAULT_CHUNK_SIZE, data_dir: Path = DEFAULT_RAW_DIR) -> None:
        """
            'Index' CLI command will  go through all the files pointed by 'data_dir',
            and chunk the content of the files at 'max_chun_size'.
        """
        chunked_files: list[Chunk] = []
        chunk_list: ChunkList = ChunkList()
        if isinstance(max_chunk_size, int) and 1 <= max_chunk_size <= 2000 and not isinstance(max_chunk_size, bool):
            chunker = Chunker(max_chunk_size)
            print(f"Valid max_chunk_size provided, its value is set to {max_chunk_size}.")
        else:
            print("WARNING: You should provide an integer between 1 and 2000.\nEnding current process...")
            return
        if isinstance(data_dir, str) and Path.is_dir(data_dir):
            valid_files = chunker.filter_files(Path(data_dir))
            print(f"Valid directory path provided, looking through files in {data_dir}.")
        else:
            print(f"WARNING: You provided an invalid directory path.\nEnding current process...")
            return
        chunked_files = chunker.chunk_files(valid_files)
        chunk_list.chunks.extend(chunked_files)
        
        if not Path(DATA_INGESTED_PATH).is_dir():
            os.makedirs("data/processed", exist_ok=True)
        with open("data/processed/chunkings.json", "w") as f:
            f.write(chunk_list.model_dump_json(indent=2))
        return


    def search(self, query: str | None = None, k: int = DEFAULT_K) -> None | list[tuple[int, int]]:
        """
            'Search' CLI command which will manipulate the ingested data,
            and return the top-k most relevant resources for a single query.
        """
        if query is None or isinstance(query, (bool, list, tuple, dict)):
            print("WARNING: You should provide a query as text.\n"
                  "Usage: search \"<your question>\" --k <int>\n"
                  "Ending current process...")
            return None
        query = str(query)
        if not query.strip():
            print("WARNING: The query is empty.\n"
                  "Ending current process...")
            return None
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            print("WARNING: k should be an integer greater than or equal "
                  "to 1.\nEnding current process...")
            return None
        chunk_list = load_chunks(Path(DATA_INGESTED_PATH))
        if chunk_list is None:
            return None
        print(f"Loaded {len(chunk_list.chunks)} chunks. "
              f"Searching top {k} for: {query!r}")
        bm25 = BM25(chunk_list)
        results = bm25.score(query, k)
        if not results:
            print("No chunk matches the query.")
            return None
        for i, score in results:
            chunk = chunk_list.chunks[i]
            self.top_chunks.append(chunk)
            print(f"{score:.3f}  {chunk.file_path} "
                  f"[{chunk.first_character_index}:"
                  f"{chunk.last_character_index}]")
        return results

    def answer(self, query: str, k: int) -> None:
        chunked_data = self.search(query, k)
        if not chunked_data:
            return None
        if not self.top_chunks:
            return None
        answer = Answer()
        result = answer.single_query(query, self.top_chunks)
        print(result)

