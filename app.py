"""InsightForge Streamlit BI dashboard and RAG assistant."""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from data_analysis import (
    calculate_kpis,
    demographic_sales,
    filter_data,
    generate_business_insights,
    load_and_prepare_data,
    rank_products,
    rank_regions,
    sales_over_time,
    satisfaction_over_time,
    satisfaction_summary,
)
from evaluation import build_expected_answers, run_evaluation
from rag_pipeline import ask_question, clear_session_history, create_rag_chain, create_retriever, _source_fingerprint

load_dotenv()

st.set_page_config(
    page_title="InsightForge",
    page_icon="📊",
    layout="wide",
)

EXAMPLE_QUESTIONS = [
    "Which product generated the highest total sales?",
    "Which region is underperforming?",
    "How did sales trend by month?",
    "What customer segments have the highest satisfaction?",
    "What recommendations would improve sales?",
]


@st.cache_data
def get_base_data() -> pd.DataFrame:
    return load_and_prepare_data()


@st.cache_resource
def get_rag_chain(knowledge_fingerprint: str):
    _ = knowledge_fingerprint
    retriever = create_retriever()
    return create_rag_chain(retriever)


def render_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")
    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()
    date_range = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    start_date = pd.Timestamp(date_range[0]) if isinstance(date_range, tuple) else pd.Timestamp(min_date)
    end_date = pd.Timestamp(date_range[1]) if isinstance(date_range, tuple) and len(date_range) > 1 else pd.Timestamp(max_date)

    products = st.sidebar.multiselect("Product", sorted(df["Product"].unique()), default=list(df["Product"].unique()))
    regions = st.sidebar.multiselect("Region", sorted(df["Region"].unique()), default=list(df["Region"].unique()))
    genders = st.sidebar.multiselect(
        "Customer gender",
        sorted(df["Customer_Gender"].unique()),
        default=list(df["Customer_Gender"].unique()),
    )
    age_bands = st.sidebar.multiselect(
        "Age band",
        ["18-25", "26-35", "36-45", "46-55", "56+"],
        default=["18-25", "26-35", "36-45", "46-55", "56+"],
    )

    return filter_data(
        df,
        start_date=start_date,
        end_date=end_date,
        products=products,
        regions=regions,
        genders=genders,
        age_bands=age_bands,
    )


def render_kpis(filtered_df: pd.DataFrame) -> None:
    kpis = calculate_kpis(filtered_df)
    cols = st.columns(4)
    cols[0].metric("Total Sales", f"${kpis['total_sales']:,.0f}")
    cols[1].metric("Average Sale", f"${kpis['average_sales']:,.0f}")
    cols[2].metric("Median Sale", f"${kpis['median_sales']:,.0f}")
    cols[3].metric("Std Dev", f"${kpis['std_sales']:,.0f}")
    cols = st.columns(4)
    cols[0].metric("Min Sale", f"${kpis['min_sales']:,.0f}")
    cols[1].metric("Max Sale", f"${kpis['max_sales']:,.0f}")
    cols[2].metric("Transactions", f"{kpis['transaction_count']:,}")
    cols[3].metric("Avg Satisfaction", f"{kpis['average_satisfaction']:.2f}")


def render_dashboard(filtered_df: pd.DataFrame) -> None:
    st.subheader("Sales Dashboard")
    render_kpis(filtered_df)

    tab_trends, tab_products, tab_regions, tab_demo, tab_sat = st.tabs(
        ["Trends", "Products", "Regions", "Demographics", "Satisfaction"]
    )

    with tab_trends:
        trend_freq = st.selectbox("Trend frequency", ["Daily", "Monthly", "Quarterly", "Yearly"])
        freq_map = {"Daily": "D", "Monthly": "ME", "Quarterly": "QE", "Yearly": "YE"}
        include_partial = st.checkbox(
            "Include partial periods",
            value=False,
            help="Partial periods occur when the selected date range starts or ends mid-period.",
        )
        full_trend_df = sales_over_time(filtered_df, freq_map[trend_freq])
        partial_count = int(full_trend_df["Is_Partial"].sum())
        trend_df = (
            full_trend_df
            if include_partial
            else full_trend_df[~full_trend_df["Is_Partial"]].reset_index(drop=True)
        )
        fig = px.line(
            trend_df,
            x="Date",
            y="Total_Sales",
            markers=True,
            title=f"{trend_freq} Sales Trend",
        )
        if include_partial and partial_count:
            partial_points = trend_df[trend_df["Is_Partial"]]
            fig.add_scatter(
                x=partial_points["Date"],
                y=partial_points["Total_Sales"],
                mode="markers",
                name="Partial period",
                marker=dict(symbol="circle-open", size=12, color="orange"),
            )
        st.plotly_chart(fig, use_container_width=True)
        if partial_count and include_partial:
            st.caption(
                f"{partial_count} partial period(s) marked with open circles — "
                "totals may understate full-period performance."
            )
        elif partial_count:
            st.caption(
                f"{partial_count} partial period(s) excluded from the chart for fair comparison."
            )

    with tab_products:
        product_df = rank_products(filtered_df)
        fig = px.bar(
            product_df,
            x="Product",
            y="Total_Sales",
            color="Average_Sales",
            title="Product Performance",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(product_df, use_container_width=True)

    with tab_regions:
        region_df = rank_regions(filtered_df)
        fig = px.bar(
            region_df,
            x="Region",
            y="Total_Sales",
            color="Average_Sales",
            title="Regional Sales Comparison",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(region_df, use_container_width=True)

    with tab_demo:
        demo = demographic_sales(filtered_df)
        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(
                demo["gender"],
                x="Customer_Gender",
                y="Total_Sales",
                color="Average_Satisfaction",
                title="Sales by Gender",
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.bar(
                demo["age_band"],
                x="Age_Band",
                y="Total_Sales",
                color="Average_Satisfaction",
                title="Sales by Age Band",
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab_sat:
        sat = satisfaction_summary(filtered_df)
        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(
                sat["by_product"],
                x="Product",
                y="Average_Satisfaction",
                title="Satisfaction by Product",
            )
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.bar(
                sat["by_region"],
                x="Region",
                y="Average_Satisfaction",
                title="Satisfaction by Region",
            )
            st.plotly_chart(fig, use_container_width=True)

        monthly_sat = satisfaction_over_time(filtered_df, "ME", exclude_partial=False)
        fig = px.line(
            monthly_sat,
            x="Date",
            y="Average_Satisfaction",
            markers=True,
            title="Average Satisfaction Over Time",
        )
        partial_sat = monthly_sat[monthly_sat["Is_Partial"]]
        if not partial_sat.empty:
            fig.add_scatter(
                x=partial_sat["Date"],
                y=partial_sat["Average_Satisfaction"],
                mode="markers",
                name="Partial period",
                marker=dict(symbol="circle-open", size=12, color="orange"),
            )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Key Business Insights")
    for insight in generate_business_insights(filtered_df):
        st.write(f"- {insight}")


def render_chat() -> None:
    st.subheader("Ask InsightForge")
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Set OPENAI_API_KEY in your .env file to use the chat assistant.")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = "streamlit-session"

    st.caption("Example questions")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for idx, question in enumerate(EXAMPLE_QUESTIONS):
        if cols[idx].button(question, key=f"example_{idx}"):
            st.session_state.pending_question = question

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask a business question about the sales data...")
    if "pending_question" in st.session_state:
        prompt = st.session_state.pop("pending_question")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing retrieved insights..."):
                try:
                    chain = get_rag_chain(_source_fingerprint())
                    answer = ask_question(chain, prompt, session_id=st.session_state.session_id)
                except Exception as exc:
                    answer = f"Unable to generate an answer: {exc}"
                st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

    if st.button("Clear chat history"):
        clear_session_history(st.session_state.session_id)
        st.session_state.messages = []
        st.rerun()


def render_evaluation() -> None:
    st.subheader("RAG Evaluation")
    st.write("Run the built-in QAEvalChain test set against grounded dataset summaries.")
    if st.button("Run evaluation"):
        if not os.getenv("OPENAI_API_KEY"):
            st.error("Set OPENAI_API_KEY in your .env file to run evaluation.")
            return
        with st.spinner("Evaluating assistant responses..."):
            summary = run_evaluation()
        st.success(
            f"Evaluation complete: {summary['correct_answers']}/{summary['total_questions']} correct "
            f"({summary['accuracy'] * 100:.0f}% accuracy)."
        )
        st.write("Recurring issues:")
        for issue in summary["recurring_issues"]:
            st.write(f"- {issue}")
        eval_df = pd.DataFrame(summary["results"])
        eval_columns = [
            "question",
            "prediction",
            "expected_answer",
            "grade",
            "score",
            "reasoning",
            "context_excerpt",
        ]
        eval_df = eval_df[[c for c in eval_columns if c in eval_df.columns]]
        st.dataframe(eval_df, use_container_width=True, hide_index=True)

    with st.expander("Expected answer test set"):
        st.dataframe(pd.DataFrame(build_expected_answers()), use_container_width=True)


def main() -> None:
    st.title("InsightForge")
    st.markdown(
        "A Streamlit Business Intelligence assistant powered by pandas analytics, "
        "Plotly visualizations, FAISS retrieval, and LangChain LCEL."
    )

    df = get_base_data()
    filtered_df = render_filters(df)

    dashboard_tab, chat_tab, eval_tab = st.tabs(["Dashboard", "Chat Assistant", "Evaluation"])
    with dashboard_tab:
        render_dashboard(filtered_df)
    with chat_tab:
        render_chat()
    with eval_tab:
        render_evaluation()


if __name__ == "__main__":
    main()
