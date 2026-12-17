from src.chunking import Chunker
from src.utils import load_chunks
from src.bm25 import BM25
from src.models import Chunk, ChunkList, RagDataset, StudentSearchResults, MinimalSearchResults, MinimalSource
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
        self.chunk_list: ChunkList | None = None
        self.bm25: BM25 | None = None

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
        print(f"Chunking {len(valid_files)} files...")
        chunked_files = chunker.chunk_files(valid_files)
        chunk_list.chunks.extend(chunked_files)
        print(f"Saving {len(chunk_list.chunks)} chunks to "
              f"{DATA_INGESTED_PATH}...")

        if not Path(DATA_INGESTED_PATH).is_dir():
            os.makedirs("data/processed", exist_ok=True)
        with open("data/processed/chunkings.json", "w") as f:
            f.write(chunk_list.model_dump_json(indent=2))
        print("Indexing done.")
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
        if self.chunk_list is None:
            print(f"Loading indexed chunks from {DATA_INGESTED_PATH}...")
            self.chunk_list = load_chunks(Path(DATA_INGESTED_PATH))
            if self.chunk_list is None:
                return None
            print(f"Loaded {len(self.chunk_list.chunks)} chunks.")
        if self.bm25 is None:
            print("Building BM25 index...")
            self.bm25 = BM25(self.chunk_list)
        print(f"Searching top {k} sources for: {query!r}...")
        results = self.bm25.score(query, k)
        if not results:
            print("No chunk matches the query.")
            return None
        print(f"Top {len(results)} sources:")
        for i, score in results:
            chunk = self.chunk_list.chunks[i]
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
        print("Loading the language model (Qwen/Qwen3-0.6B)...")
        answer = Answer()
        print(f"Generating answer from {len(self.top_chunks)} sources...")
        result = answer.single_query(query, self.top_chunks)
        self.top_chunks = []
        print("\nAnswer:")
        print(result)

    def search_dataset(self, dataset_path: str, k: int,
                       save_directory: str) -> None:
        # Must be checked before open(): open() treats an int or a bool
        # (e.g. a bare --dataset_path flag = True = 1) as a file descriptor
        # and would read from / close stdin or stdout.
        if not isinstance(dataset_path, str) or not dataset_path.strip():
            print("WARNING: dataset_path should be the path of a dataset "
                  "file, e.g. data/datasets/UnansweredQuestions/"
                  "dataset_docs_public.json.\nEnding current process...")
            return
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            print("WARNING: k should be an integer greater than or equal "
                  "to 1.\nEnding current process...")
            return
        if not isinstance(save_directory, str) or not save_directory.strip():
            print("WARNING: save_directory should be a directory path, e.g. "
                  "data/output/search_results/UnansweredQuestions.\n"
                  "Ending current process...")
            return
        save_dir = Path(save_directory)
        if save_dir.exists() and not save_dir.is_dir():
            print(f"WARNING: '{save_dir}' exists and is not a directory.\n"
                  "Ending current process...")
            return
        output_path = save_dir / Path(dataset_path).name
        if output_path.exists():
            print(f"WARNING: '{output_path}' already exists, choose another "
                  "save_directory.\nEnding current process...")
            return
        try:
            with open(dataset_path, 'r', encoding="utf-8") as f:
                questions = json.load(f)
                validate = RagDataset.model_validate(questions)
        except (OSError, ValueError, KeyError, TypeError):
            print(f"WARNING: Something went wrong while trying to extract data from {dataset_path}.\n"
                  "Ending current process...\n")
            return
        search_results = StudentSearchResults(search_results=[], k=k)
        for i in validate.rag_questions:
            self.top_chunks = []
            search = self.search(i.question, k)
            if search is None and self.chunk_list is None:
                return
            if search is None:
                continue
            try:
                minimal_resources = [MinimalSource.model_validate(j)
                                     for j in self.top_chunks]
            except ValueError:
                continue
            minimal_search = MinimalSearchResults(
                question_id=i.question_id,
                question=i.question,
                retrieved_sources=minimal_resources,
            )
            search_results.search_results.append(minimal_search)
        try:
            save_dir.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(search_results.model_dump_json(indent=2))
        except OSError:
            print(f"WARNING: Could not write the results to "
                  f"'{output_path}'.\nEnding current process...")
            return
        print(f"Saved student_search_results to {output_path}")

