from typing import List, Tuple
import torch
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.vectorstore import FAISSStore
from src.utils import Embedder

# This line is kept for project structure compatibility
import sys
import os
sys.path.insert(0, os.path.abspath(".."))


class EnhancedRAG:
    """An enhanced RAG system with query rewriting and reranking."""

    def __init__(
        self,
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        gen_model: str = "google/flan-t5-base",
        top_k: int = 10,
        n_rewrites: int = 2,
        rewrite_mode: str = "multiquery",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        r: int = 5,
    ):
        self.embedder = Embedder(embed_model)
        emb_dim = self.embedder.encode(["test"]).shape[1]
        self.store = FAISSStore(dim=emb_dim)

        self.top_k = top_k
        self.tok = AutoTokenizer.from_pretrained(gen_model)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gen = AutoModelForSeq2SeqLM.from_pretrained(gen_model).to(self.device)

        # Enhancements
        self.n_rewrites = n_rewrites
        self.rewrite_mode = rewrite_mode
        self.r = r
        self.reranker = CrossEncoder(reranker_model, device=str(self.device))

    def index_texts(self, texts: List[str]) -> None:
        """Encodes and stores text passages in the vector store."""
        emb = self.embedder.encode(texts)
        self.store.add(emb, texts)

    def retrieve(self, query: str, k: int = None) -> List[str]:
        """Retrieves passages from the vector store for a single query."""
        q_emb = self.embedder.encode([query])
        k = k or self.top_k
        hits, _ = self.store.search(q_emb, k)
        return hits

    def _rewrite(self, question: str) -> List[str]:
        """Generates paraphrased versions of the original question."""
        if self.rewrite_mode == "hyde":
            prompt = (
                "Write a concise, factual paragraph that would answer the question.\n"
                f"Question: {question}\nPassage:"
            )
            hyp = self.generate(prompt, max_new_tokens=96).strip()
            variants = [question, hyp]
        else:  # Default to multiquery
            prompt = (
                f"Rewrite the question into {self.n_rewrites} diverse paraphrases that keep the meaning.\n"
                f"Question: {question}\nParaphrases:"
            )
            out = self.generate(prompt, max_new_tokens=96)
            lines = [s.strip("-• ").strip() for s in out.split("\n") if len(s.strip()) > 3]
            variants = [question] + lines[: self.n_rewrites]
        
        # Deduplicate while preserving order
        return list(dict.fromkeys(variants))

    def _retrieve_enhanced(self, question: str, k: int = None) -> List[str]:
        """Retrieves a diverse pool of documents using query rewriting."""
        k = k or self.top_k
        queries = self._rewrite(question)
        
        pool = set()
        for q in queries:
            for passage in self.retrieve(q, k=k):
                pool.add(passage)
        return list(pool)

    def _rerank(self, question: str, passages: List[str], top_n: int) -> List[str]:
        """Reranks passages based on relevance to the original question."""
        if not passages:
            return []
        
        pairs = [(question, p) for p in passages]
        with torch.inference_mode():
            scores = self.reranker.predict(pairs)
        
        order = sorted(range(len(passages)), key=lambda i: float(scores[i]), reverse=True)
        return [passages[i] for i in order][:top_n]

    def _prompt(
        self,
        question: str,
        contexts: List[str],
        strategy: str = "simple",
        custom_prompt: str = None
    ) -> str:
        ctx = "\n".join(contexts)
        if custom_prompt is not None:
            # Use Python's f-string style formatting for custom prompts
            return custom_prompt.format(context=ctx, question=question)
        if strategy == "cot":
            return (
                f"Context:\n{ctx}\nQuestion: {question}\nThink carefully and answer very briefly:"
                f'''Consider the following information:
                    \n{ctx}\n 
                    Now, think of the information in the context of the following question:
                    \n{question}\n
                    Based on the question, review the information in the context of the question and generate a concise answer.
                    \n After you get the answer, compare it with the context to ensure its correctness.
                    \n Finally, provide a brief and accurate answer to the question. Do not add any or make it verbose.
                    \n Use the minimum amount of words possible.\n'''
            )
        if strategy == "persona":
            return (
                f'''You are a truthful AI agent who is careful and considers the context deeply.\n
                    \nGiven the following context:\n{ctx}
                    \nAnswer the following question:\n{question}\n'''
            )
        if strategy == "simple":
            return (
                f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer?"
                f'''Given the following context:\n{ctx}
                    \nAnswer the following question:\n{question}\n'''
            )

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        """Generates an answer from a prompt using the language model."""
        x = self.tok(prompt, return_tensors="pt", truncation=True).to(self.device)
        y = self.gen.generate(**x, max_new_tokens=max_new_tokens)
        return self.tok.decode(y[0], skip_special_tokens=True)

    def answer(
        self,
        question: str,
        k: int = None,
        strategy: str = "simple",
        custom_prompt: str = None
    ) -> Tuple[str, List[str]]:
        """Generates an answer using the full enhanced RAG pipeline."""
        # Step 1: Retrieve candidates with query rewrites
        candidates = self._retrieve_enhanced(question, k=k)
        if not candidates:
            candidates = [""]

        # Step 2: Rerank and keep the top 'r' contexts
        final_ctxs = self._rerank(question, candidates, top_n=self.r)

        # Step 3: Prompt and generate the final answer
        prompt = self._prompt(question, final_ctxs, strategy=strategy, custom_prompt=custom_prompt)
        out = self.generate(prompt)
        ans = out.split("Answer:")[-1].strip() if "Answer:" in out else out.strip()
        return ans, final_ctxs

