# InsightForge - Business Intelligence Assistant

InsightForge is a Streamlit-based Business Intelligence application for analyzing sales data and answering business questions with a Retrieval-Augmented Generation (RAG) assistant.

The project combines pandas-based analytics, Plotly visualizations, FAISS vector search, LangChain LCEL, and OpenAI models to turn `sales_data.csv` into actionable insights about sales trends, product performance, regional performance, customer demographics, satisfaction patterns, and business recommendations.

## Features

- Interactive Streamlit dashboard with KPI cards and charts
- Date, product, region, gender, and age-band filters
- Sales trend analysis by day, month, quarter, and year
- Product and regional performance rankings
- Customer demographic and satisfaction analysis
- FAISS-backed RAG knowledge base built from generated business summaries
- Chat assistant powered by LangChain LCEL and OpenAI
- In-memory chat history for follow-up questions
- Built-in QAEvalChain evaluation workflow

## Project Structure

```text
.
├── app.py                  # Streamlit dashboard, chat assistant, and evaluation UI
├── data_analysis.py        # Data loading, validation, KPIs, summaries, and knowledge docs
├── rag_pipeline.py         # FAISS vector store, retriever, LCEL RAG chain, and chat memory
├── prompts.py              # Prompt templates for business insight and RAG answers
├── evaluation.py           # QAEvalChain-based evaluation for assistant responses
├── requirements.txt        # Python dependencies
├── task.md                 # Capstone implementation plan and acceptance criteria
└── data/
    └── sales_data.csv      # Source sales dataset
```

Generated files such as `faiss_index/`, `evaluation_results.json`, `.env`, and virtual environments are excluded from version control.

## Dataset

The application expects `data/sales_data.csv` with the following columns:

- `Date`
- `Product`
- `Region`
- `Sales`
- `Customer_Age`
- `Customer_Gender`
- `Customer_Satisfaction`

During loading, the project validates required columns, parses dates, converts numeric fields, and creates derived fields such as month, quarter, year, and age band.

## Setup

1. Clone the repository:

```bash
git clone <your-repository-url>
cd Capstone_BI
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=your_openai_api_key_here
```

The dashboard can load without an API key, but the chat assistant, FAISS embedding creation, and evaluation workflow require `OPENAI_API_KEY`.

## Run the Application

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

The app includes three main sections:

- `Dashboard`: KPI cards, sales trends, product and regional comparisons, demographics, and satisfaction charts.
- `Chat Assistant`: Ask natural-language business questions grounded in the generated analysis summaries.
- `Evaluation`: Run the built-in test set and review answer quality results.

## Example Questions

- Which product generated the highest total sales?
- Which region is underperforming?
- How did sales trend by month?
- What customer segments have the highest satisfaction?
- What recommendations would improve sales?

## Run Evaluation from the Terminal

You can also run the evaluation workflow directly:

```bash
python evaluation.py
```

This builds the expected-answer test set, asks the RAG assistant each question, evaluates responses with QAEvalChain, and writes results to `evaluation_results.json`.

## How the RAG Pipeline Works

1. `data_analysis.py` loads and validates the dataset.
2. Analysis functions generate KPIs, rankings, trend summaries, satisfaction summaries, and recommendations.
3. These summaries are converted into LangChain `Document` objects.
4. `rag_pipeline.py` embeds the documents with OpenAI embeddings and stores them in FAISS.
5. The assistant retrieves relevant summaries and answers with a LangChain LCEL chain.
6. Chat memory keeps follow-up questions connected within the current session.

## Notes for GitHub Upload

- Do not commit `.env`.
- Do not commit `.venv/`.
- Do not commit generated FAISS indexes or evaluation output unless you intentionally want to share them.
- Keep `data/sales_data.csv` in `data/` so the default paths work without code changes.

