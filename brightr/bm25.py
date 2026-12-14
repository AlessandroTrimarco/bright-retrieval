"""BM25 exactly as BRIGHT's official `retrieval_bm25` (retrievers.py):

pyserini's default Lucene English analyzer (Porter stemming + English stopwords), gensim's
LuceneBM25Model with k1=0.9, b=0.4, scores over the whole corpus, excluded_ids removed, top 1000.
The only change is speed: top-k is taken with a stable numpy argsort, which yields the same
order as the official stable Python sort.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np


def _ensure_java_home():
    if os.environ.get("JAVA_HOME"):
        return
    java = shutil.which("java")
    if java:
        os.environ["JAVA_HOME"] = str(Path(java).resolve().parent.parent)


class BM25Index:
    def __init__(self, doc_ids: list[str], documents: list[str]):
        _ensure_java_home()
        from gensim.corpora import Dictionary
        from gensim.models import LuceneBM25Model
        from gensim.similarities import SparseMatrixSimilarity
        from pyserini import analysis

        self.analyzer = analysis.Analyzer(analysis.get_lucene_analyzer())
        corpus = [self.analyzer.analyze(x) for x in documents]
        self.dictionary = Dictionary(corpus)
        self.model = LuceneBM25Model(dictionary=self.dictionary, k1=0.9, b=0.4)
        bm25_corpus = self.model[list(map(self.dictionary.doc2bow, corpus))]
        self.index = SparseMatrixSimilarity(bm25_corpus, num_docs=len(corpus), num_terms=len(self.dictionary),
                                            normalize_queries=False, normalize_documents=False)
        self.doc_ids = list(doc_ids)
        self.pos = {d: i for i, d in enumerate(self.doc_ids)}

    def scores(self, query: str) -> np.ndarray:
        q = self.model[self.dictionary.doc2bow(self.analyzer.analyze(query))]
        return np.asarray(self.index[q], dtype=np.float64)

    def search(self, query: str, excluded: list[str], k: int = 1000) -> dict[str, float]:
        s = self.scores(query)
        for did in set(excluded):
            if did != "N/A" and did in self.pos:
                s[self.pos[did]] = -np.inf
        order = np.argsort(-s, kind="stable")[:k]
        return {self.doc_ids[i]: float(s[i]) for i in order if np.isfinite(s[i])}
