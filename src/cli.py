from src.chunking import Chunker
from src.utils import load_chunks, tokenizer
from src.models import Chunk, ChunkList
from pathlib import Path
from tqdm import tqdm
import json
import os

DFAULT_CHUNK_SIZE = 2000
DEFAULT_RAW_DIR = "data/raw"
DATA_INGESTED_PATH = "data/processed/chunkings.json"
DEFAULT_K = 10


class Cli():

    def index(self, max_chunk_size: int = DFAULT_CHUNK_SIZE, data_dir: Path = DEFAULT_RAW_DIR):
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


    def search(self, query: str | None , k: int = DEFAULT_K) -> None:
        """
            'Search' CLI command which will manipulate the ingested data,
            and return the top-k most relevant resources for a single query.
        """
        if query is None or isinstance(query, (bool, list, tuple, dict)):
            print("WARNING: You should provide a query as text.\n"
                  "Usage: search \"<your question>\" --k <int>\n"
                  "Ending current process...")
            return
        query = str(query)
        if not query.strip():
            print("WARNING: The query is empty.\n"
                  "Ending current process...")
            return
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            print("WARNING: k should be an integer greater than or equal "
                  "to 1.\nEnding current process...")
            return
        chunk_list = load_chunks(Path(DATA_INGESTED_PATH))
        if chunk_list is None:
            return
        print(f"Loaded {len(chunk_list.chunks)} chunks. "
              f"Searching top {k} for: {query!r}")

        tokenize_dict = tokenizer(chunk_list)
        print(tokenize_dict)

        # --- 4. BM25 (to implement) --------------------------------------
        # Approach, step by step. Steps a-d happen ONCE, before any query;
        # put them in their own class so search_dataset can reuse them.
        #
        # a. Tokenizer: one function, text -> list of terms
        #    (lowercase, split on anything that is not a letter or digit).
        #    The SAME function must be used for chunks and for queries,
        #    otherwise their terms never match.
        #
        # b. For every chunk: tokenize its text and count each term.
        #    That count is the term frequency f(q, D).
        #    Also keep the chunk's length |D| = its number of terms.
        #
        # c. Corpus statistics:
        #    - N      = number of chunks
        #    - avgdl  = average chunk length (in terms)
        #    - n(q)   = document frequency: in how many chunks q appears
        #    - IDF(q) = ln((N - n(q) + 0.5) / (n(q) + 0.5) + 1)
        #      -> rare terms get a high IDF, common ones a low IDF.
        #
        # d. Inverted index: term -> {chunk position: term frequency}.
        #    Lets a query visit only the chunks that contain its terms
        #    instead of all of them (this is what makes search fast).
        #
        # e. Scoring one query (k1 ~ 1.5, b ~ 0.75):
        #    - tokenize the query with the same tokenizer
        #    - for each query term found in the inverted index, for each
        #      chunk containing it, add to that chunk's score:
        #        IDF(q) * f * (k1 + 1) / (f + k1 * (1 - b + b * |D| / avgdl))
        #      * f * (k1 + 1) / (f + k1 ...) -> repeats count less and less
        #      * |D| / avgdl -> long chunks are slightly penalised
        #    - query terms not in the index contribute nothing
        #
        # f. Sort chunks by score (highest first) and keep the top k.
        #    Fewer than k matching chunks: return what there is.
        #    No matching chunk at all (e.g. "zzzzz"): return nothing.
        #
        # g. Output: convert each chosen Chunk to a plain MinimalSource
        #    (file_path, first_character_index, last_character_index)
        #    and print them, e.g. as a MinimalSearchResults in JSON.
