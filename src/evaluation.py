# src/evaluation.py
from typing import List, Dict
import os

from datasets import Dataset
from evaluate import load as hf_load
from ragas import evaluate as ragas_eval
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_openai import ChatOpenAI

# 1. Load API key from file.
# This makes the key available as an environment variable for other libraries to use.
key_path = os.path.join(os.path.dirname(__file__), "..", "api.key")
try:
    with open(key_path, "r") as f:
        os.environ["OPENAI_API_KEY"] = f.read().strip()
except FileNotFoundError:
    # Only raise an error if the key is not in the file AND not already in the environment.
    if "OPENAI_API_KEY" not in os.environ:
        raise RuntimeError(
            f"Create '{key_path}' with your OpenAI key or set OPENAI_API_KEY in env"
        )

# 2. Instantiate LangChain client. It will automatically use the API key from the environment.
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def squad_em_f1(preds: List[str], refs: List[str]) -> Dict[str, float]:
    """Compute Exact Match and F1 on SQuAD."""
    metric = hf_load("squad")
    P = [{"id": str(i), "prediction_text": p} for i, p in enumerate(preds)]
    R = [{"id": str(i), "answers": {"text": [r], "answer_start": [0]}} for i, r in enumerate(refs)]
    return metric.compute(predictions=P, references=R)


def to_ragas_ds(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    gts: List[str],
) -> Dataset:
    """Build a Dataset in the format RAGAS expects."""
    # NOTE: The column name 'contexts' is used for compatibility with recent RAGAS versions.
    return Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truths": [[g] for g in gts],
        }
    )


def ragas_scores(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    gts: List[str],
) -> Dict[str, float]:
    """Run RAGAS evaluation with gpt-4o-mini."""
    ds = to_ragas_ds(questions, answers, contexts, gts)
    result = ragas_eval(
        dataset=ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
    )
    return result.to_pandas().iloc[0].to_dict()

