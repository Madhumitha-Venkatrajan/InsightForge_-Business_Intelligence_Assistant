"""QAEvalChain-based evaluation for InsightForge responses."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_classic.evaluation.qa import QAEvalChain
from langchain_openai import ChatOpenAI

from data_analysis import (
    load_and_prepare_data,
    peak_period_total,
    rank_products,
    rank_regions,
    sales_over_time,
    satisfaction_summary,
)
from rag_pipeline import ask_question, build_vector_store, create_rag_chain, create_retriever, retrieve_documents

load_dotenv()

RESULTS_PATH = Path(__file__).parent / "evaluation_results.json"


def build_expected_answers(df: pd.DataFrame | None = None) -> list[dict[str, str]]:
    """Create a small test set with dataset-grounded expected answers."""
    if df is None:
        df = load_and_prepare_data()

    products = rank_products(df)
    regions = rank_regions(df)
    satisfaction = satisfaction_summary(df)
    top_product = products.iloc[0]["Product"]
    bottom_region = regions.iloc[-1]["Region"]
    top_sat_segment = satisfaction["by_age_band"].iloc[0]["Age_Band"]
    monthly_total, peak_month, _ = peak_period_total(df, "ME")
    monthly = sales_over_time(df, "ME")
    partial_months = monthly.loc[monthly["Is_Partial"], "Date"].dt.strftime("%Y-%m").tolist()
    peak_month_label = peak_month.strftime("%B %Y") if peak_month is not None else "a complete month"
    partial_clause = ""
    if partial_months:
        partial_clause = (
            f" Partial months ({', '.join(partial_months)}) are excluded from peak comparisons."
        )

    return [
        {
            "question": "Which product generated the highest total sales?",
            "expected_answer": (
                f"{top_product} generated the highest total sales among all products "
                f"with {products.iloc[0]['Total_Sales']:,.0f} in total sales."
            ),
        },
        {
            "question": "Which region is underperforming?",
            "expected_answer": (
                f"{bottom_region} is the weakest-performing region with total sales of "
                f"{regions.iloc[-1]['Total_Sales']:,.0f}."
            ),
        },
        {
            "question": "How did sales trend by month?",
            "expected_answer": (
                "Monthly sales vary across the dataset with seasonal peaks and dips; "
                f"the strongest complete month is {peak_month_label} with approximately "
                f"{monthly_total:,.0f} in total sales.{partial_clause}"
            ),
        },
        {
            "question": "What customer segments have the highest satisfaction?",
            "expected_answer": (
                f"The {top_sat_segment} age band has the highest average customer satisfaction "
                f"at {satisfaction['by_age_band'].iloc[0]['Average_Satisfaction']:.2f} among age bands."
            ),
        },
        {
            "question": "What recommendations would improve sales?",
            "expected_answer": (
                "Focus on underperforming regions, strengthen weaker products with promotions, "
                "and replicate tactics from high-satisfaction customer segments."
            ),
        },
    ]


def run_evaluation(
    test_cases: list[dict[str, str]] | None = None,
    model_name: str = "gpt-4o-mini",
) -> dict:
    """Evaluate RAG answers against expected responses using QAEvalChain."""
    if test_cases is None:
        test_cases = build_expected_answers()

    vector_store = build_vector_store()
    retriever = create_retriever(vector_store)
    chain = create_rag_chain(retriever, model_name=model_name, temperature=0)
    llm = ChatOpenAI(model=model_name, temperature=0)

    predictions = []
    references = []
    questions = []
    contexts = []

    for case in test_cases:
        question = case["question"]
        answer = ask_question(chain, question, session_id="evaluation")
        docs = retrieve_documents(retriever, question)
        context = "\n\n".join(doc.page_content for doc in docs)

        questions.append(question)
        predictions.append(answer)
        references.append(case["expected_answer"])
        contexts.append(context)

    eval_chain = QAEvalChain.from_llm(llm)
    raw_results = eval_chain.evaluate(
        examples=[{"query": q, "answer": r} for q, r in zip(questions, references)],
        predictions=[{"result": p} for p in predictions],
    )
    graded_results = [eval_chain._prepare_output(r) for r in raw_results]

    rows = []
    correct_count = 0
    for idx, grade in enumerate(graded_results):
        score = grade.get("score")
        if score == 1:
            correct_count += 1
        rows.append(
            {
                "question": questions[idx],
                "prediction": predictions[idx],
                "expected_answer": references[idx],
                "context_excerpt": contexts[idx][:300],
                "grade": grade.get("value"),
                "score": score,
                "reasoning": grade.get("reasoning") or grade.get("results", ""),
            }
        )

    summary = {
        "total_questions": len(rows),
        "correct_answers": correct_count,
        "accuracy": round(correct_count / len(rows), 2) if rows else 0.0,
        "recurring_issues": _summarize_issues(rows),
        "results": rows,
    }

    RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    return summary


def _summarize_issues(rows: list[dict]) -> list[str]:
    """Capture recurring evaluation issues for reporting."""
    issues = []
    incorrect = [row for row in rows if row.get("score") != 1]
    if not incorrect:
        issues.append("No major answer-quality issues detected in the evaluation set.")
        return issues

    if any("region" in row["question"].lower() for row in incorrect):
        issues.append("Some regional performance answers were incomplete or imprecise.")
    if any("recommend" in row["question"].lower() for row in incorrect):
        issues.append("Recommendation answers occasionally lacked concrete actions.")
    if any("month" in row["question"].lower() for row in incorrect):
        issues.append("Monthly trend answers sometimes omitted numeric trend details.")
    if len(issues) == 0:
        issues.append("Incorrect answers were mostly minor phrasing differences.")
    return issues


if __name__ == "__main__":
    results = run_evaluation()
    print(json.dumps({k: v for k, v in results.items() if k != "results"}, indent=2))
