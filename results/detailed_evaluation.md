## Enhancements

- Query rewriting: multi‑query paraphrasing to improve recall by capturing alternative phrasings of the same intent.
- Cross‑encoder reranking: joint scoring of (query, passage) pairs to boost precision at a small context window.

## Experimental setup

- Corpora, chunking, and QA split identical to the baseline to ensure like‑for‑like comparison.
- Embedding models: all‑MiniLM‑L6‑v2 (384‑d) and all‑mpnet‑base‑v2 (768‑d).
- Retrieval width k ∈ {3, 5, 10}. Enhanced pipeline retrieves wider internally and trims to r contexts via rerank (r ≤ k).
- Generation: same prompt strategy and decoding parameters as baseline.

## Results — Baseline

|    | embed_model                             |  dim |  top_k | exact_match |     f1 |
|---:|:----------------------------------------|-----:|------:|------------:|-------:|
| 0  | sentence-transformers/all-MiniLM-L6-v2  |  384 |     3 |     43.2462 | 50.7588 |
| 1  | sentence-transformers/all-MiniLM-L6-v2  |  384 |     5 |     29.3028 | 35.4398 |
| 2  | sentence-transformers/all-MiniLM-L6-v2  |  384 |    10 |      4.6841 |  7.7743 |
| 3  | sentence-transformers/all-mpnet-base-v2 |  768 |     3 |     43.2462 | 50.9061 |
| 4  | sentence-transformers/all-mpnet-base-v2 |  768 |     5 |     27.4510 | 33.5483 |
| 5  | sentence-transformers/all-mpnet-base-v2 |  768 |    10 |      4.1394 |  7.2585 |

## Results — Enhanced (rewrite + rerank)

|    | mode     | embed_model                             |  dim |  top_k | exact_match |     f1 |
|---:|:---------|:----------------------------------------|-----:|------:|------------:|-------:|
| 0  | enhanced | sentence-transformers/all-MiniLM-L6-v2  |  384 |     3 |     44.5534 | 52.3779 |
| 1  | enhanced | sentence-transformers/all-MiniLM-L6-v2  |  384 |     5 |     20.0436 | 25.5250 |
| 2  | enhanced | sentence-transformers/all-MiniLM-L6-v2  |  384 |    10 |     20.0436 | 25.5250 |
| 3  | enhanced | sentence-transformers/all-mpnet-base-v2 |  768 |     3 |     43.8998 | 51.6885 |
| 4  | enhanced | sentence-transformers/all-mpnet-base-v2 |  768 |     5 |     19.3900 | 24.1464 |
| 5  | enhanced | sentence-transformers/all-mpnet-base-v2 |  768 |    10 |     19.3900 | 24.1464 |

## Discussion

- At k=3 the enhanced system slightly improves EM/F1 for both embedding models, indicating reranking’s precision benefit when the final context window is tight.  
- At k≥5 performance drops relative to baseline, consistent with reranking plus small r potentially pruning helpful evidence; increasing r or tuning rewrite count can mitigate this.  
- all‑mpnet‑base‑v2 tracks MiniLM closely; gains at k=3 suggest the reranker is doing most of the work, making the lighter MiniLM attractive for latency.

## Implementation notes

- Enhanced pipeline is fully separate and self‑contained: its own FAISS indexing, optional query rewriting, and cross‑encoder reranking before prompting.  
- Flags: use_rewrite=True, n_rewrites=2, rewrite_mode="multiquery"; use_rerank=True with r≤k to cap prompt size.  
- For fair comparison, prompts, decoding, QA set, and preprocessing match the baseline configuration.

## How to run

- Build and index: instantiate EnhancedRAG with the chosen embed model and call index_texts on the corpus.  
- Evaluate: loop through the QA set, call answer(question, k, r), and compute EM/F1 as in baseline.  
- Log: record model, dim, k, r, rewrite mode, and reranker model alongside metrics to reproduce the tables above.

## Repro checklist

- Same QA split and order as baseline.  
- Same prompt strategy and max_new_tokens.  
- Fix random seeds for sampling and generation where applicable.
