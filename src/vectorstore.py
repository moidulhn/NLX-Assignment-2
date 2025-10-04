from typing import List, Tuple
import numpy as np
import faiss

class FAISSStore:
    """A simple FAISS-based vector store for text passages."""

    def __init__(self, dim: int = 384):
        """
        Initializes the vector store.
        
        Args:
            dim (int): The dimensionality of the vectors to be stored.
        """
        self.index = faiss.IndexFlatL2(dim)
        self.texts: List[str] = []

    def add(self, embeds: np.ndarray, texts: List[str]) -> None:
        """
        Adds embeddings and their corresponding texts to the store.
        
        Args:
            embeds (np.ndarray): A numpy array of embeddings.
            texts (List[str]): A list of text passages corresponding to the embeddings.
        """
        # Ensure embeddings are in the correct format for FAISS (contiguous float32 array)
        embeds = np.ascontiguousarray(embeds.astype("float32", copy=False))
        if embeds.ndim == 1:
            embeds = embeds.reshape(1, -1)
        
        self.index.add(embeds)
        self.texts.extend(texts)

    def search(self, query_emb: np.ndarray, k: int) -> Tuple[List[str], np.ndarray]:
        """
        Searches the vector store for the top k most similar passages.
        
        Args:
            query_emb (np.ndarray): The embedding of the query.
            k (int): The number of top results to return.
            
        Returns:
            A tuple containing a list of the matched text passages and a numpy array
            of their distances from the query.
        """
        if query_emb.ndim == 1:
            query_emb = query_emb.reshape(1, -1)
        
        # Guard against searching an empty index
        if self.index.ntotal == 0 or k <= 0:
            return [], np.array([])
        
        # Ensure k is not larger than the number of items in the index
        effective_k = min(k, self.index.ntotal)
        
        distances, indices = self.index.search(query_emb, effective_k)
        
        if indices is None or indices.size == 0:
            return [], np.array([])
            
        # Map indices back to the stored texts
        idxs = [int(j) for j in indices[0] if 0 <= int(j) < len(self.texts)]
        hits = [self.texts[j] for j in idxs]
        
        dists_array = distances[0] if distances is not None and distances.size else np.array([])
        
        return hits, dists_array
