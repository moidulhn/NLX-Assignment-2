To reproduce the findings, please follow these steps:

1.  **Clone the Repository:**
    ```bash
    git clone <your-repository-url>
    cd <your-repository-name>
    ```

2.  **Set Up Environment:** Create a Python virtual environment and install the required packages.
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    pip install -r requirements.txt
    ```

3.  **Download Data:** Place the `RAG Mini Wikipedia` dataset into the `data/raw/` directory.

4.  **Run Evaluation:** The primary evaluation and analysis can be run from the Jupyter Notebook provided.
    * Open and run the cells in `notebooks/system_evaluation.ipynb`.
    * This notebook will load the data, build the FAISS indices, run the evaluations for both the Naive and Enhanced RAG systems across all parameter configurations, and generate the tables presented in this report.