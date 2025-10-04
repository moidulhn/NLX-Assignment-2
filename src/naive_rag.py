from typing import List, Tuple
import numpy as np
from src.vectorstore import FAISSStore
from sentence_transformers import SentenceTransformer  
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from src.utils import Embedder
import os, sys
sys.path.insert(0, os.path.abspath(".."))

class NaiveRAG:
    '''A simple Retrieval-Augmented Generation (RAG) system.'''
    def __init__(self, embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 gen_model: str = "google/flan-t5-base", top_k: int = 3):
        self.embedder = Embedder(embed_model)
        try:
            st_model = SentenceTransformer(embed_model)
            emb_dim = st_model.get_sentence_embedding_dimension()
        except Exception:
            emb_dim = self.embedder.encode(["test"]).shape[1]
        self.store = FAISSStore(dim=emb_dim)
        # self.store = FAISSStore(dim=384)
        self.top_k = top_k
        self.tok = AutoTokenizer.from_pretrained(gen_model)
        # self.gen = AutoModelForSeq2SeqLM.from_pretrained(gen_model)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gen = AutoModelForSeq2SeqLM.from_pretrained(gen_model).to(self.device)


    def index_texts(self, texts: List[str]) -> None:
        emb = self.embedder.encode(texts)
        self.store.add(emb, texts)

    def retrieve(self, query: str, k: int = None) -> List[str]:
        q = self.embedder.encode([query])
        k = k or self.top_k
        hits, _ = self.store.search(q, k)
        return hits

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
        ctxs = self.retrieve(question, k=k)
        if not ctxs:
            ctxs = [""]  # guard against empty retrieval
        prompt = self._prompt(question, ctxs, strategy=strategy, custom_prompt=custom_prompt)
        # print(f"Prompt:\n{prompt}\n{'-'*40}")
        out = self.generate(prompt)
        ans = out.split("Answer:")[-1].strip() if "Answer:" in out else out.strip()
        return ans, ctxs

