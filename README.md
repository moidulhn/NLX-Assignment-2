# Assignment 2: From Naive RAG to Production Patterns

This project involves the implementation, evaluation, and comparison of two Retrieval-Augmented Generation (RAG) systems. The goal is to understand the real-world trade-offs between a simple baseline system and a more complex, enhanced system with production-grade features.

### Key Features
* **Naive RAG:** A straightforward implementation of a retrieve-then-read RAG pipeline.
* **Enhanced RAG:** An advanced pipeline featuring **Multi-Query Rewriting** and **Cross-Encoder Reranking**.
* **Systematic Evaluation:** Both systems are benchmarked on the RAG Mini Wikipedia dataset using SQuAD metrics (Exact Match and F1-Score).
* **Parameter Experimentation:** The analysis explores the impact of varying the number of retrieved documents (`top_k`) and the embedding model used.

---
### Setup and Installation

To get started, clone the repository and set up the Python environment.

1.  **Clone the Repository:**
    ```bash
    git clone <your-repository-url>
    cd <your-repository-name>
    ```

2.  **Create a Virtual Environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
---
### How to Run

The main evaluation and analysis are conducted within the `system_evaluation.ipynb` notebook.

1.  Place the **RAG Mini Wikipedia** dataset in the `data/raw/` directory.
2.  Launch Jupyter Notebook or VS Code and open `notebooks/system_evaluation.ipynb`.
3.  Run the cells in the notebook sequentially. The notebook will handle:
    * Loading and preprocessing the data.
    * Building the FAISS vector stores.
    * Running evaluations for both Naive and Enhanced RAG systems across all parameter configurations.
    * Generating the final results tables and analysis.

---
Open AI error is attached in the root repository