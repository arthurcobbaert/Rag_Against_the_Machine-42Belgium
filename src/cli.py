from src.chunking import Chunker
from pathlib import Path

DFAULT_CHUNK_SIZE = 2000
DEFAULT_RAW_DIR = "data/raw"

class Cli():

    def index(self, max_chunk_size: int = DFAULT_CHUNK_SIZE, data_dir: Path = DEFAULT_RAW_DIR):
        if isinstance(max_chunk_size, int) and 1 <= max_chunk_size <= 2000 and not isinstance(max_chunk_size, bool):
            chunker = Chunker(max_chunk_size)
            print(f"Valid max_chunk_size, its value is {max_chunk_size}.")
        else:
            print("You should provide an integer between 1 and 2000.")
            return
        if isinstance(data_dir, str) and Path.is_dir(data_dir):
            chunker.filter_files(Path(data_dir))
        else:
            print(f"You provided an invalid directory path.")
            return
