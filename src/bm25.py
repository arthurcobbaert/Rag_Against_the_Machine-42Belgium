import math
import re
from tqdm import tqdm
from src.models import ChunkList


class BM25():

    def __init__(self, chunk_list: ChunkList, k1: float = 1.5,
                 b: float = 0.75) -> None:
        self.chunk_list = chunk_list
        self.k1 = k1
        self.b = b
        self.tf, self.df, self.lengths = self.get_frequency(chunk_list)
        self.n = len(chunk_list.chunks)
        self.avgdl = self.average_length()
        self.idf = self.compute_idf()

    def tokenize(self, text: str) -> list[str]:
        """Split a text into lowercase terms (letters and digits).

        Used for the chunks AND the query, so both are split the same way.
        """
        return re.findall(r"[a-z0-9]+", text.lower())

    def get_frequency(self, chunk_list: ChunkList
                      ) -> tuple[list[dict[str, int]], dict[str, int],
                                 list[int]]:
        tf_list: list[dict[str, int]] = []
        df_dict: dict[str, int] = {}
        lengths: list[int] = []
        for chunk in tqdm(chunk_list.chunks,
                          desc="Extracting info for BM25..."):
            term_counts: dict[str, int] = {}
            terms = self.tokenize(chunk.text)
            for term in terms:
                if term not in term_counts:
                    term_counts[term] = 1
                    if term not in df_dict:
                        df_dict[term] = 1
                    else:
                        df_dict[term] += 1
                else:
                    term_counts[term] += 1
            tf_list.append(term_counts)
            lengths.append(len(terms))
        return tf_list, df_dict, lengths

    def average_length(self) -> float:
        """Average number of terms per chunk (avgdl)."""
        if self.n == 0:
            return 0.0
        return sum(self.lengths) / self.n

    def compute_idf(self) -> dict[str, float]:
        """IDF of every term: ln((N - n(q) + 0.5) / (n(q) + 0.5) + 1)."""
        idf: dict[str, float] = {}
        for term, df in self.df.items():
            idf[term] = math.log((self.n - df + 0.5) / (df + 0.5) + 1)
        return idf

    def term_frequency(self, term: str, i: int) -> float:
        """BM25 TF part for one term in chunk i (saturation + length)."""
        f = self.tf[i][term]
        ratio = self.lengths[i] / self.avgdl
        return (f * (self.k1 + 1)
                / (f + self.k1 * (1 - self.b + self.b * ratio)))

    def score(self, query: str, k: int) -> list[tuple[int, float]]:
        """Calulating the BM25 chunk score, against each query term that matches."""
        query_terms = [term for term in set(self.tokenize(query))
                       if term in self.idf]
        chunk_score: dict[int, float] = {}
        for i, term_counts in enumerate(self.tf):
            score = 0.0
            for term in query_terms:
                if term in term_counts:
                    score += self.idf[term] * self.term_frequency(term, i)
            if score > 0:
                chunk_score[i] = score
        ranked = sorted(chunk_score.items(), key=lambda item: item[1],
                        reverse=True)
        return ranked[:k]
