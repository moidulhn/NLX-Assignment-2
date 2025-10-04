import os
from typing import List
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import tiktoken

def _load_table(path: str) -> pd.DataFrame:
    """Loads a DataFrame from a CSV or Parquet file."""
    p = str(path)
    if p.startswith("hf://") or p.lower().endswith(".parquet"):
        return pd.read_parquet(p)
    return pd.read_csv(p)

def load_passages(path: str) -> pd.DataFrame:
    """Loads and preprocesses passage data from a file."""
    df = _load_table(path)
    if "passage" not in df.columns and "text" in df.columns:
        df = df.rename(columns={"text": "passage"})
    if "id" not in df.columns:
        df = df.reset_index(drop=True).rename(columns={"index": "id"})
    df["passage"] = df["passage"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return df

def load_qa(path: str) -> pd.DataFrame:
    """Loads and preprocesses question-answer data from a file."""
    df = _load_table(path)
    if "question" not in df.columns and "query" in df.columns:
        df = df.rename(columns={"query": "question"})
    if "answer" not in df.columns and "answers" in df.columns:
        def _first(a):
            try:
                if isinstance(a, dict) and "text" in a and len(a["text"]) > 0:
                    return str(a["text"][0])
            except Exception:
                pass
            return str(a)
        df["answer"] = df["answers"].apply(_first)
    if "id" not in df.columns:
        df = df.reset_index(drop=True).rename(columns={"index": "id"})
    df["question"] = df["question"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["answer"]  = df["answer"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return df

def count_tokens(text: str) -> int:
    """Counts the number of tokens in a string using tiktoken."""
    enc = tiktoken.get_encoding("cl100k_base")
    s = "" if pd.isna(text) else str(text)
    return len(enc.encode(s))

class Embedder:
    """A wrapper for SentenceTransformer to encode text."""
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64):
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encodes a list of texts into numpy arrays."""
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            batch_size=self.batch_size,
            show_progress_bar=False
        )
        return embeddings.astype("float32")

def ensure_dir(path: str) -> None:
    """Ensures that a directory exists, creating it if necessary."""
    os.makedirs(path, exist_ok=True)
