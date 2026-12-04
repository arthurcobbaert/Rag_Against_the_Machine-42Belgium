


class Chunker():
    def  __init__(self, max_chunk_size: int):
        self.max_chunk_size = max_chunk_size

    def filter_files(self, root_data_path: str):
        print(f"We reached filter files and our root data path is {root_data_path}.")
        print(f"Max_chunk_size is {self.max_chunk_size}")
