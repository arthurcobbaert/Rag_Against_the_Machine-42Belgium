from pathlib import Path
import os


DATA_INGESTED_PATH = "data/processed"
    def chunk_files(self, valid_files: list[Path]) -> None:
        for i in valid_files:
            try:
                with open(i, 'r', encoding="utf-8") as f:
                    file_size = os.path.getsize(i)
                    if file_size == 0:
                        print(f"WARNING: Was not able to validate file in path '{i}'.")
                        continue
                self.chunk(i)
            except Exception:
                print(f"WARNING: Was not able to validate file in path '{i}'.")
                continue

    def chunk(self, file: Path) -> None:

    if str(file).endswith(".md"):


