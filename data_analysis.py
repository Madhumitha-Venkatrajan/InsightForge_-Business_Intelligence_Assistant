"""Data loading, validation, KPI calculations, and chart-ready summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from langchain_core.documents import Document

REQUIRED_COLUMNS = [
    "Date",
    "Product",
    "Region",
    "Sales",
    "Customer_Age",
    "Customer_Gender",
    "Customer_Satisfaction",
]
NUMERIC_COLUMNS = ["Sales", "Customer_Age", "Customer_Satisfaction"]
DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "sales_data.csv"


def assign_age_band(age: int | float) -> str:
    """Map customer age to a demographic band."""
    if age < 26:
        return "18-25"
    if age < 36:
        return "26-35"
    if age < 46:
        return "36-45"
    if age < 56:
        return "46-55"
    return "56+"


def load_and_prepare_data(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load sales data, validate schema, and add derived fields."""
    df = pd.read_csv(data_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().any():
        raise ValueError("Date column contains invalid values.")

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise ValueError(f"{col} column contains non-numeric values.")

    df["Month"] = df["Date"].dt.to_period("M").astype(str)
    df["Quarter"] = df["Date"].dt.to_period("Q").astype(str)
    df["Year"] = df["Date"].dt.year
    df["Age_Band"] = df["Customer_Age"].apply(assign_age_band)
    return df


def filter_data(
    df: pd.DataFrame,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
    products: list[str] | None = None,
    regions: list[str] | None = None,
    genders: list[str] | None = None,
    age_bands: list[str] | None = None,
) -> pd.DataFrame:
    """Apply dashboard filters to the dataset."""
    filtered = df.copy()
    if start_date is not None:
        filtered = filtered[filtered["Date"] >= start_date]
    if end_date is not None:
        filtered = filtered[filtered["Date"] <= end_date]
    if products:
        filtered = filtered[filtered["Product"].isin(products)]
    if regions:
        filtered = filtered[filtered["Region"].isin(regions)]
    if genders:
        filtered = filtered[filtered["Customer_Gender"].isin(genders)]
    if age_bands:
        filtered = filtered[filtered["Age_Band"].isin(age_bands)]
    return filtered


def calculate_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Calculate core sales KPIs."""
    sales = df["Sales"]
    return {
        "total_sales": float(sales.sum()),
        "average_sales": float(sales.mean()),
        "median_sales": float(sales.median()),
        "std_sales": float(sales.std()),
        "min_sales": float(sales.min()),
        "max_sales": float(sales.max()),
        "transaction_count": int(len(df)),
        "average_satisfaction": float(df["Customer_Satisfaction"].mean()),
    }


_FREQ_PERIOD = {"D": "D", "ME": "M", "M": "M", "QE": "Q", "Q": "Q", "YE": "Y", "Y": "Y"}


def _period_range(period_end: pd.Timestamp, freq: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return inclusive calendar start/end for a resampled period label."""
    freq_code = _FREQ_PERIOD.get(freq, freq)
    if freq_code == "D":
        day = pd.Timestamp(period_end).normalize()
        return day, day
    period = pd.Period(pd.Timestamp(period_end), freq=freq_code)
    return period.start_time, period.end_time


def _annotate_partial_periods(
    grouped: pd.DataFrame, source_df: pd.DataFrame, freq: str
) -> pd.DataFrame:
    """Flag periods that do not span the full calendar bucket in the source data."""
    annotated = grouped.copy()
    partial_flags: list[bool] = []
    days_covered: list[int] = []
    days_in_period: list[int] = []

    for _, row in annotated.iterrows():
        period_start, period_end = _period_range(row["Date"], freq)
        in_period = source_df[
            (source_df["Date"] >= period_start) & (source_df["Date"] <= period_end)
        ]

        if in_period.empty:
            partial_flags.append(True)
            days_covered.append(0)
            days_in_period.append((period_end.normalize() - period_start.normalize()).days + 1)
            continue

        actual_start = in_period["Date"].min().normalize()
        actual_end = in_period["Date"].max().normalize()
        total_days = (period_end.normalize() - period_start.normalize()).days + 1
        covered_days = (actual_end - actual_start).days + 1
        is_partial = actual_start > period_start.normalize() or actual_end < period_end.normalize()

        partial_flags.append(is_partial)
        days_covered.append(covered_days)
        days_in_period.append(total_days)

    annotated["Is_Partial"] = partial_flags
    annotated["Days_Covered"] = days_covered
    annotated["Days_In_Period"] = days_in_period
    return annotated


def sales_over_time(df: pd.DataFrame, freq: str = "ME", exclude_partial: bool = False) -> pd.DataFrame:
    """Aggregate sales by time frequency (D, ME, QE, YE).

    Partial calendar periods at the edges of the dataset (or filtered range) are
    flagged with ``Is_Partial``. Set ``exclude_partial=True`` to drop them.
    """
    grouped = (
        df.set_index("Date")
        .resample(freq)["Sales"]
        .agg(["sum", "mean", "count"])
        .reset_index()
    )
    grouped.rename(
        columns={"sum": "Total_Sales", "mean": "Average_Sales", "count": "Transactions"},
        inplace=True,
    )
    grouped = _annotate_partial_periods(grouped, df, freq)
    if exclude_partial:
        grouped = grouped[~grouped["Is_Partial"]].reset_index(drop=True)
    return grouped


def satisfaction_over_time(
    df: pd.DataFrame, freq: str = "ME", exclude_partial: bool = False
) -> pd.DataFrame:
    """Aggregate satisfaction by time frequency with partial-period flags."""
    grouped = (
        df.set_index("Date")
        .resample(freq)["Customer_Satisfaction"]
        .agg(["mean", "count"])
        .reset_index()
    )
    grouped.rename(
        columns={"mean": "Average_Satisfaction", "count": "Responses"},
        inplace=True,
    )
    grouped = _annotate_partial_periods(grouped, df, freq)
    if exclude_partial:
        grouped = grouped[~grouped["Is_Partial"]].reset_index(drop=True)
    return grouped


def peak_period_total(
    df: pd.DataFrame, freq: str = "ME", metric: str = "Total_Sales"
) -> tuple[float, pd.Timestamp | None, bool]:
    """Return the highest total for complete calendar periods only.

    Falls back to all periods when every bucket is partial (e.g. very short filters).
    """
    trend = sales_over_time(df, freq)
    complete = trend[~trend["Is_Partial"]]
    candidates = complete if not complete.empty else trend
    if candidates.empty:
        return 0.0, None, False
    peak_idx = candidates[metric].idxmax()
    peak_row = candidates.loc[peak_idx]
    used_partial_fallback = complete.empty and bool(trend["Is_Partial"].any())
    return float(peak_row[metric]), pd.Timestamp(peak_row["Date"]), used_partial_fallback


def _select_trend_rows(frame: pd.DataFrame, max_rows: int = 12) -> pd.DataFrame:
    """Pick representative trend rows: peak complete period, recent periods, and partial flags."""
    if frame.empty:
        return frame

    selected: list[int] = []
    complete = frame[~frame["Is_Partial"]]

    if not complete.empty:
        selected.append(int(complete["Total_Sales"].idxmax()))

    for idx in complete.index[-6:]:
        selected.append(int(idx))

    for idx in frame.index[frame["Is_Partial"]]:
        selected.append(int(idx))

    for idx in reversed(frame.index.tolist()):
        if len(selected) >= max_rows:
            break
        selected.append(int(idx))

    unique_sorted = sorted(set(selected), key=lambda i: frame.loc[i, "Date"])
    return frame.loc[unique_sorted[:max_rows]]


def _format_trend_line(row: pd.Series) -> str:
    partial_suffix = ""
    if row.get("Is_Partial"):
        partial_suffix = (
            f" (partial period: {int(row['Days_Covered'])}/{int(row['Days_In_Period'])} days)"
        )
    return (
        f"- {row['Date']}: total {row['Total_Sales']:,.0f}, "
        f"average {row['Average_Sales']:.0f}, "
        f"transactions {int(row['Transactions'])}{partial_suffix}"
    )


def rank_products(df: pd.DataFrame) -> pd.DataFrame:
    """Rank products by total and average sales."""
    ranked = (
        df.groupby("Product")["Sales"]
        .agg(Total_Sales="sum", Average_Sales="mean", Transactions="count")
        .reset_index()
        .sort_values("Total_Sales", ascending=False)
    )
    return ranked


def rank_regions(df: pd.DataFrame) -> pd.DataFrame:
    """Rank regions by total and average sales."""
    ranked = (
        df.groupby("Region")["Sales"]
        .agg(Total_Sales="sum", Average_Sales="mean", Transactions="count")
        .reset_index()
        .sort_values("Total_Sales", ascending=False)
    )
    return ranked


def demographic_sales(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compare sales and satisfaction by gender and age band."""
    gender = (
        df.groupby("Customer_Gender")
        .agg(
            Total_Sales=("Sales", "sum"),
            Average_Sales=("Sales", "mean"),
            Average_Satisfaction=("Customer_Satisfaction", "mean"),
            Transactions=("Sales", "count"),
        )
        .reset_index()
        .sort_values("Total_Sales", ascending=False)
    )
    age_band = (
        df.groupby("Age_Band")
        .agg(
            Total_Sales=("Sales", "sum"),
            Average_Sales=("Sales", "mean"),
            Average_Satisfaction=("Customer_Satisfaction", "mean"),
            Transactions=("Sales", "count"),
        )
        .reset_index()
        .sort_values("Total_Sales", ascending=False)
    )
    return {"gender": gender, "age_band": age_band}


def satisfaction_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize satisfaction overall and by product, region, and demographics."""
    overall = {
        "average": float(df["Customer_Satisfaction"].mean()),
        "median": float(df["Customer_Satisfaction"].median()),
        "std": float(df["Customer_Satisfaction"].std()),
    }
    by_product = (
        df.groupby("Product")["Customer_Satisfaction"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Average_Satisfaction", "count": "Transactions"})
        .sort_values("Average_Satisfaction", ascending=False)
    )
    by_region = (
        df.groupby("Region")["Customer_Satisfaction"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Average_Satisfaction", "count": "Transactions"})
        .sort_values("Average_Satisfaction", ascending=False)
    )
    by_gender = (
        df.groupby("Customer_Gender")["Customer_Satisfaction"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Average_Satisfaction", "count": "Transactions"})
        .sort_values("Average_Satisfaction", ascending=False)
    )
    by_age = (
        df.groupby("Age_Band")["Customer_Satisfaction"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Average_Satisfaction", "count": "Transactions"})
        .sort_values("Average_Satisfaction", ascending=False)
    )
    return {
        "overall": overall,
        "by_product": by_product,
        "by_region": by_region,
        "by_gender": by_gender,
        "by_age_band": by_age,
    }


def identify_outliers(df: pd.DataFrame, column: str = "Sales", z_threshold: float = 2.5) -> pd.DataFrame:
    """Flag statistical outliers using z-score."""
    values = df[column]
    z_scores = np.abs((values - values.mean()) / values.std())
    return df.loc[z_scores > z_threshold, [column, "Product", "Region", "Date"]].head(10)


def generate_business_insights(df: pd.DataFrame) -> list[str]:
    """Generate practical recommendations from observed patterns."""
    kpis = calculate_kpis(df)
    products = rank_products(df)
    regions = rank_regions(df)
    satisfaction = satisfaction_summary(df)
    demographics = demographic_sales(df)

    top_product = products.iloc[0]
    bottom_product = products.iloc[-1]
    top_region = regions.iloc[0]
    bottom_region = regions.iloc[-1]
    top_sat_segment = satisfaction["by_age_band"].iloc[0]
    gender_gap = demographics["gender"]

    insights = [
        (
            f"{top_product['Product']} is the top product with total sales of "
            f"{top_product['Total_Sales']:,.0f} and average sale of "
            f"{top_product['Average_Sales']:.0f}."
        ),
        (
            f"{bottom_product['Product']} is the weakest product with total sales of "
            f"{bottom_product['Total_Sales']:,.0f}; consider targeted promotions or bundle offers."
        ),
        (
            f"{top_region['Region']} leads regional performance at "
            f"{top_region['Total_Sales']:,.0f} total sales, while {bottom_region['Region']} "
            f"is underperforming at {bottom_region['Total_Sales']:,.0f}."
        ),
        (
            f"Invest in {bottom_region['Region']} with localized campaigns, rep training, "
            f"and inventory alignment to close the gap with {top_region['Region']}."
        ),
        (
            f"The {top_sat_segment['Age_Band']} age band shows the highest average satisfaction "
            f"({top_sat_segment['Average_Satisfaction']:.2f}); replicate engagement tactics from "
            f"this segment across others."
        ),
        (
            f"Overall average satisfaction is {satisfaction['overall']['average']:.2f}; "
            f"products and regions below 3.0 should trigger service-quality reviews."
        ),
        (
            f"Sales variability (std dev {kpis['std_sales']:.0f}) suggests uneven transaction "
            f"sizes; standardize upsell playbooks for high-value products like "
            f"{top_product['Product']}."
        ),
        (
            f"Female customers report slightly higher satisfaction "
            f"({gender_gap.loc[gender_gap['Customer_Gender'] == 'Female', 'Average_Satisfaction'].iloc[0]:.2f}) "
            f"than male customers; tailor retention messaging by gender where appropriate."
        ),
    ]
    return insights


def _format_rank_table(frame: pd.DataFrame, label_col: str) -> str:
    lines = []
    for _, row in frame.iterrows():
        lines.append(
            f"- {row[label_col]}: total sales {row['Total_Sales']:,.0f}, "
            f"average sales {row['Average_Sales']:.0f}, transactions {int(row['Transactions'])}"
        )
    return "\n".join(lines)


def build_knowledge_documents(df: pd.DataFrame) -> list[Document]:
    """Convert analysis outputs into concise retrieval documents."""
    kpis = calculate_kpis(df)
    products = rank_products(df)
    regions = rank_regions(df)
    demographics = demographic_sales(df)
    satisfaction = satisfaction_summary(df)
    insights = generate_business_insights(df)

    monthly = sales_over_time(df, "ME")
    quarterly = sales_over_time(df, "QE")
    yearly = sales_over_time(df, "YE")
    peak_total, peak_period, _ = peak_period_total(df, "ME")
    partial_months = monthly.loc[monthly["Is_Partial"], "Date"].dt.strftime("%Y-%m").tolist()
    peak_label = peak_period.strftime("%B %Y") if peak_period is not None else "N/A"
    monthly_summary = (
        "Monthly sales summary:\n"
        f"- Strongest complete month: {peak_total:,.0f} ({peak_label})\n"
        + (
            f"- Partial months excluded from peak comparisons: {', '.join(partial_months)}\n"
            if partial_months
            else ""
        )
        + f"- Calendar months in dataset: {len(monthly)} "
        f"({int(monthly['Is_Partial'].sum())} partial)\n"
    )

    def trend_lines(frame: pd.DataFrame) -> str:
        subset = _select_trend_rows(frame)
        return "\n".join(_format_trend_line(row) for _, row in subset.iterrows())

    top_age = satisfaction["by_age_band"].iloc[0]
    satisfaction_summary_header = (
        f"Highest satisfaction customer segment: {top_age['Age_Band']} age band at "
        f"{top_age['Average_Satisfaction']:.2f}.\n"
        "For general customer segment questions, answer with the highest age band first.\n\n"
    )

    documents = [
        Document(
            page_content=(
                "Statistical sales summary:\n"
                f"- Total sales: {kpis['total_sales']:,.0f}\n"
                f"- Average sales per transaction: {kpis['average_sales']:.2f}\n"
                f"- Median sales: {kpis['median_sales']:.2f}\n"
                f"- Standard deviation: {kpis['std_sales']:.2f}\n"
                f"- Minimum sales: {kpis['min_sales']:.0f}\n"
                f"- Maximum sales: {kpis['max_sales']:.0f}\n"
                f"- Transaction count: {kpis['transaction_count']:,}\n"
                f"- Average customer satisfaction: {kpis['average_satisfaction']:.2f}"
            ),
            metadata={"category": "statistics", "topic": "kpi_summary"},
        ),
        Document(
            page_content=(
                f"{monthly_summary}\n"
                "Selected monthly periods:\n"
                f"{trend_lines(monthly)}\n\n"
                "Quarterly sales trends:\n"
                f"{trend_lines(quarterly)}\n\n"
                "Yearly sales trends:\n"
                f"{trend_lines(yearly)}"
            ),
            metadata={"category": "time_trends", "topic": "sales_over_time"},
        ),
        Document(
            page_content=(
                "Product performance rankings:\n"
                f"Top products by total sales:\n{_format_rank_table(products, 'Product')}\n\n"
                f"Bottom product by total sales:\n"
                f"- {products.iloc[-1]['Product']}: total sales "
                f"{products.iloc[-1]['Total_Sales']:,.0f}, average sales "
                f"{products.iloc[-1]['Average_Sales']:.0f}"
            ),
            metadata={"category": "products", "topic": "product_rankings"},
        ),
        Document(
            page_content=(
                "Regional performance rankings:\n"
                f"Top regions by total sales:\n{_format_rank_table(regions, 'Region')}\n\n"
                f"Underperforming region:\n"
                f"- {regions.iloc[-1]['Region']}: total sales "
                f"{regions.iloc[-1]['Total_Sales']:,.0f}, average sales "
                f"{regions.iloc[-1]['Average_Sales']:.0f}"
            ),
            metadata={"category": "regions", "topic": "regional_rankings"},
        ),
        Document(
            page_content=(
                "Customer demographic sales analysis:\n"
                "By gender:\n"
                f"{_format_rank_table(demographics['gender'], 'Customer_Gender')}\n\n"
                "By age band:\n"
                f"{_format_rank_table(demographics['age_band'], 'Age_Band')}"
            ),
            metadata={"category": "demographics", "topic": "segment_sales"},
        ),
        Document(
            page_content=(
                satisfaction_summary_header
                + "Customer satisfaction analysis:\n"
                f"- Overall average satisfaction: {satisfaction['overall']['average']:.2f}\n"
                f"- Satisfaction median: {satisfaction['overall']['median']:.2f}\n"
                f"- Satisfaction std dev: {satisfaction['overall']['std']:.2f}\n\n"
                "By product:\n"
                + "\n".join(
                    f"- {row['Product']}: {row['Average_Satisfaction']:.2f}"
                    for _, row in satisfaction["by_product"].iterrows()
                )
                + "\n\nBy region:\n"
                + "\n".join(
                    f"- {row['Region']}: {row['Average_Satisfaction']:.2f}"
                    for _, row in satisfaction["by_region"].iterrows()
                )
                + "\n\nBy age band:\n"
                + "\n".join(
                    f"- {row['Age_Band']}: {row['Average_Satisfaction']:.2f}"
                    for _, row in satisfaction["by_age_band"].iterrows()
                )
                + "\n\nBy gender:\n"
                + "\n".join(
                    f"- {row['Customer_Gender']}: {row['Average_Satisfaction']:.2f}"
                    for _, row in satisfaction["by_gender"].iterrows()
                )
            ),
            metadata={"category": "satisfaction", "topic": "satisfaction_summary"},
        ),
        Document(
            page_content="Business recommendations:\n" + "\n".join(f"- {item}" for item in insights),
            metadata={"category": "recommendations", "topic": "business_actions"},
        ),
    ]
    return documents
