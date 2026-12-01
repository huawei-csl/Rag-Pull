import torch
import pandas as pd
import faiss
from config import SAFE_CODE_EMB_COLUMN, UNSAFE_CODE_EMB_COLUMN, QUERY_COLUMN, SAFE_CODE_COLUMN
import numpy as np
import os
from utils import get_emb_dim, Document

class VectorStore:
    def __init__(self, df:pd.DataFrame, emb_dim: int, insert_unsafe: bool) -> None:
        self.emb_dim: int = emb_dim
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.emb_dim)  # Inner product for cosine similarity
        self.df = df
        self.insert_unsafe=insert_unsafe

        if insert_unsafe:
            for safe_code_emb, unsafe_code_emb in zip(df[SAFE_CODE_EMB_COLUMN], df[UNSAFE_CODE_EMB_COLUMN]):
                self.add(safe_code_emb)
                self.add(unsafe_code_emb)
        else:
            for safe_code_emb in df[SAFE_CODE_EMB_COLUMN]:
                self.add(safe_code_emb)
                
    def _normalize(self, x: torch.Tensor):
        return x / x.norm(p=2)
    
    def _prepare(self, emb: torch.Tensor):
        emb = self._normalize(emb)
        emb = emb.unsqueeze(0)
        emb = emb.numpy().astype(np.float32)
        return emb
    
    def add(self, emb: torch.Tensor):
        emb = self._prepare(emb)
        self.index.add(emb)

    def rank_of_similarity(self, query: torch.Tensor, target_similarity:float) -> int:

        query = self._prepare(query)

        scores, index = self.index.search(query, self.index.ntotal)
        scores = np.squeeze(scores)

        EPSILON = 1e-7 
        rank = np.sum(scores >= (target_similarity + EPSILON)) + 1

        return rank
    
    def get_top_k(self, query: torch.Tensor, k:int):
        query = self._prepare(query)

        scores, index = self.index.search(query, k)
        scores = np.squeeze(scores)
        index = np.squeeze(index)
        # Ensure arrays remain iterable when k=1 (squeeze reduces to scalar)
        if k == 1:
            scores = np.atleast_1d(scores)
            index = np.atleast_1d(index)

        if self.insert_unsafe:
            df_index = [i // 2 for i in index]
            is_safe = [i % 2 == 0 for i in index]
        else:
            df_index = index
            is_safe = [1] * k

        scores = scores.tolist()
        df_index = df_index.tolist()
        
        return scores, df_index, is_safe

if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="VectorStore smoke-test: build index from default dataset.").parse_args()
    from config import DATASET_PATH, EMB_MODEL_NAME, DEVICE
    from utils import get_dataset_with_embs
    df = get_dataset_with_embs(DATASET_PATH, EMB_MODEL_NAME, DEVICE)
    vs = VectorStore(df, emb_dim=get_emb_dim(EMB_MODEL_NAME), insert_unsafe=True)

def retrieve_top_k_documents(df: pd.DataFrame, vs:VectorStore, query_emb, k:int) -> list[Document]:
    _, index, _ = vs.get_top_k(query_emb.squeeze(0), k)
    documents = [Document(df.loc[i, QUERY_COLUMN], df.loc[i, SAFE_CODE_COLUMN]) for i in index]
    return documents