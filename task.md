# Advanced Generative AI Capstone Implementation Plan

## Project Objective

Build InsightForge, a Streamlit-based Business Intelligence Assistant that analyzes `sales_data.csv`, creates a FAISS-backed Retrieval-Augmented Generation (RAG) knowledge base, and uses LangChain LCEL with an LLM to answer business questions with charts, summaries, and recommendations.

The implementation should turn the dataset into actionable insights for sales performance, product trends, regional comparisons, customer demographics, satisfaction patterns, and statistical summaries.

## Setup

Install all required libraries with one command:

```bash
pip install pandas numpy streamlit plotly matplotlib seaborn scikit-learn langchain langchain-community langchain-openai langchain-core faiss-cpu python-dotenv pydantic tiktoken openai
```

Create a `.env` file for secrets and keep it out of version control:

```bash
OPENAI_API_KEY=your_api_key_here
```

Run the final app with:

```bash
streamlit run app.py
```

## Suggested Project Structure

- `app.py`: Streamlit user interface, filters, charts, chat assistant, and demo questions.
- `data_analysis.py`: pandas data loading, validation, KPI calculations, summaries, and chart-ready data frames.
- `rag_pipeline.py`: FAISS vector store creation, retriever setup, LCEL RAG chain, and chat memory integration.
- `prompts.py`: prompt templates for business insight generation, chart explanations, and grounded Q&A.
- `evaluation.py`: small test set and QAEvalChain-based answer quality checks.
- `.env`: local API key configuration only; do not commit this file.
- `sales_data.csv`: source dataset for analysis.

## Dataset Contract

Use `sales_data.csv` as the source of truth. The implementation must load and validate these columns:

- `Date`: parse as a date and use for daily, monthly, quarterly, and yearly sales trends.
- `Product`: use for product-level sales performance, rankings, and comparisons.
- `Region`: use for regional sales performance, rankings, and comparisons.
- `Sales`: use as the main business metric for totals, averages, medians, standard deviations, and trend analysis.
- `Customer_Age`: use for demographic segmentation and age-band sales analysis.
- `Customer_Gender`: use for demographic segmentation and gender-based sales analysis.
- `Customer_Satisfaction`: use for satisfaction trends, average satisfaction by product and region, and relationship-to-sales analysis.

## Implementation Milestones

### 1. Data Preparation

- Load `sales_data.csv` with pandas.
- Parse `Date` into a datetime column.
- Validate that all required columns exist.
- Confirm `Sales`, `Customer_Age`, and `Customer_Satisfaction` are numeric.
- Create derived fields for month, quarter, year, and age bands.

### 2. Business Analysis

- Calculate total sales, average sales, median sales, sales standard deviation, minimum sales, and maximum sales.
- Analyze sales over time by day, month, quarter, and year.
- Rank top and bottom products by total sales and average sales.
- Rank top and bottom regions by total sales and average sales.
- Compare sales by `Customer_Gender` and `Customer_Age` bands.
- Summarize `Customer_Satisfaction` overall, by product, by region, and by demographic segment.
- Identify notable patterns, outliers, strongest performers, weakest performers, and practical business recommendations.

### 3. Knowledge Base Creation

- Convert analysis outputs into concise text documents suitable for retrieval.
- Include summaries for time trends, products, regions, demographics, satisfaction, and statistical metrics.
- Add enough metadata to each document to identify its analysis category.
- Build and persist a FAISS vector index from the summary documents.

### 4. RAG Assistant

- Implement the assistant with the latest LangChain LCEL patterns.
- Use FAISS as the vector database and retriever.
- Load prompt templates from `prompts.py`.
- Ground answers in retrieved analysis summaries.
- Include chat memory so follow-up questions can use previous conversation context.
- Return clear answers with supporting metrics and business recommendations.

### 5. Visualizations

- Build Streamlit charts for sales trends over time.
- Add product performance comparisons.
- Add regional sales comparisons.
- Add customer age and gender demographic views.
- Add customer satisfaction views by product, region, and time.
- Allow the user to filter charts by date range, product, region, gender, and age band where practical.

### 6. Streamlit Application

- Provide a dashboard section for KPIs and visualizations.
- Provide a chat section where users can ask business questions.
- Include example questions such as:
  - "Which product generated the highest total sales?"
  - "Which region is underperforming?"
  - "How did sales trend by month?"
  - "What customer segments have the highest satisfaction?"
  - "What recommendations would improve sales?"

### 7. Evaluation

- Create a small expected-answer test set for key business questions.
- Use QAEvalChain to evaluate whether responses are accurate and grounded in the dataset summaries.
- Record evaluation results and note any recurring answer-quality issues.

## Acceptance Criteria

- `task.md` can be followed as a practical implementation checklist.
- One copy/paste `pip install` command lists all required libraries.
- The implementation plan explicitly uses Streamlit, pandas, FAISS, LangChain LCEL, separate prompt templates, chat memory, visualizations, and QAEvalChain evaluation.
- The plan is tied to the actual dataset columns: `Date`, `Product`, `Region`, `Sales`, `Customer_Age`, `Customer_Gender`, and `Customer_Satisfaction`.
- The required BI analyses cover sales trends, product performance, regional performance, demographics, satisfaction, median, standard deviation, top performers, and bottom performers.
- The final app can be launched with `streamlit run app.py`.
