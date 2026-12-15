"""Week 5: Comprehensive Agribusiness Analysis and Strategic Recommendations

Uses the simulated Maharashtra agribusiness dataset from the Week 3/4 tasks.
Place this script beside the CSV file, or keep the CSV in a Dataset/ folder.

Install dependencies:
    pip install pandas numpy matplotlib scipy scikit-learn

Run:
    python Week_5_Agribusiness_Analysis.py

Note: The dataset is simulated for educational purposes and is not official
agricultural statistics. Model metrics may vary if the dataset or split changes.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, ttest_ind
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "Week_5_Output"
CHART_DIR = OUTPUT_DIR / "Charts"
OUTPUT_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)


def locate_dataset():
    """Find the project CSV in the script folder or common Dataset folders."""
    candidates = [
        BASE_DIR / "Week_3_Agribusiness_Simulated_Dataset.csv",
        BASE_DIR / "Dataset" / "Week_3_Agribusiness_Simulated_Dataset.csv",
        BASE_DIR / "Agribusiness_Simulated_Dataset.csv",
        BASE_DIR / "Dataset" / "Agribusiness_Simulated_Dataset.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Dataset CSV not found. Place 'Week_3_Agribusiness_Simulated_Dataset.csv' "
        "beside this script or inside a Dataset/ folder."
    )


def load_and_prepare_data(csv_path):
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["index"], errors="ignore").drop_duplicates()

    numeric_columns = [
        "Year", "Area_Hectares", "Rainfall_mm",
        "Yield_Tonnes_per_Hectare", "Production_Tonnes",
        "Cost_per_Hectare_INR", "Total_Cost_INR",
        "Market_Price_INR_per_Tonne", "Revenue_INR", "Profit_INR",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in ["Crop", "Region"]:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip().str.title()

    required = [
        "Year", "Region", "Crop", "Area_Hectares", "Rainfall_mm",
        "Yield_Tonnes_per_Hectare", "Production_Tonnes",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.dropna(subset=required).copy()
    return df


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(CHART_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def perform_analysis(df):
    print("\n========== DATA OVERVIEW ==========")
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nMissing values by column:\n", df.isna().sum())
    print("\nYield descriptive statistics:\n", df["Yield_Tonnes_per_Hectare"].describe())

    # Summary tables
    crop_summary = df.groupby("Crop").agg(
        Total_Production_Tonnes=("Production_Tonnes", "sum"),
        Average_Yield_Tonnes_per_Hectare=("Yield_Tonnes_per_Hectare", "mean"),
        Average_Rainfall_mm=("Rainfall_mm", "mean"),
    ).reset_index()

    region_summary = df.groupby("Region").agg(
        Total_Production_Tonnes=("Production_Tonnes", "sum"),
        Average_Yield_Tonnes_per_Hectare=("Yield_Tonnes_per_Hectare", "mean"),
    ).reset_index()

    year_summary = df.groupby("Year").agg(
        Total_Production_Tonnes=("Production_Tonnes", "sum"),
        Average_Yield_Tonnes_per_Hectare=("Yield_Tonnes_per_Hectare", "mean"),
    ).reset_index()

    crop_summary.to_csv(OUTPUT_DIR / "crop_summary.csv", index=False)
    region_summary.to_csv(OUTPUT_DIR / "region_summary.csv", index=False)
    year_summary.to_csv(OUTPUT_DIR / "year_summary.csv", index=False)

    print("\nCrop-wise summary:\n", crop_summary.round(2).to_string(index=False))
    print("\nRegion-wise summary:\n", region_summary.round(2).to_string(index=False))
    print("\nYear-wise summary:\n", year_summary.round(2).to_string(index=False))

    # Financial overview, where available in the source dataset
    if {"Revenue_INR", "Profit_INR", "Total_Cost_INR"}.issubset(df.columns):
        total_revenue = df["Revenue_INR"].sum()
        total_profit = df["Profit_INR"].sum()
        total_cost = df["Total_Cost_INR"].sum()
        profit_margin = (total_profit / total_revenue * 100) if total_revenue else np.nan
        print("\n========== ESTIMATED FINANCIAL OVERVIEW ==========")
        print(f"Total estimated revenue: Rs. {total_revenue:,.2f}")
        print(f"Total estimated cost:    Rs. {total_cost:,.2f}")
        print(f"Total estimated profit:  Rs. {total_profit:,.2f}")
        print(f"Estimated profit margin: {profit_margin:.2f}%")

    # Correlation and a simple hypothesis test
    correlation, p_value = pearsonr(
        df["Rainfall_mm"], df["Yield_Tonnes_per_Hectare"]
    )
    print("\n========== RAINFALL AND YIELD ==========")
    print(f"Pearson correlation: {correlation:.3f}")
    print(f"P-value: {p_value:.4f}")
    if p_value < 0.05:
        print("Interpretation: The correlation is statistically significant at 5%.")
    else:
        print("Interpretation: The correlation is not statistically significant at 5%.")

    # Illustrative comparison of yield in lower and upper rainfall halves.
    median_rainfall = df["Rainfall_mm"].median()
    lower = df.loc[df["Rainfall_mm"] <= median_rainfall, "Yield_Tonnes_per_Hectare"]
    upper = df.loc[df["Rainfall_mm"] > median_rainfall, "Yield_Tonnes_per_Hectare"]
    if len(lower) > 1 and len(upper) > 1:
        t_stat, t_p_value = ttest_ind(lower, upper, equal_var=False)
        print(f"\nWelch t-test (yield: lower vs upper rainfall): t={t_stat:.3f}, p={t_p_value:.4f}")

    # Multiple Linear Regression. Production is excluded because it is derived
    # from area multiplied by yield and could cause target leakage.
    features = ["Year", "Region", "Crop", "Area_Hectares", "Rainfall_mm"]
    target = "Yield_Tonnes_per_Hectare"
    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df[target], test_size=0.20, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["Region", "Crop"]),
            ("numeric", "passthrough", ["Year", "Area_Hectares", "Rainfall_mm"]),
        ]
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regression", LinearRegression()),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    metrics = pd.DataFrame([{
        "MAE": mae, "MSE": mse, "RMSE": rmse, "R2_Score": r2
    }])
    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    print("\n========== REGRESSION MODEL PERFORMANCE ==========")
    print(metrics.round(3).to_string(index=False))

    prediction_results = X_test.copy()
    prediction_results["Actual_Yield"] = y_test.values
    prediction_results["Predicted_Yield"] = predictions
    prediction_results.to_csv(OUTPUT_DIR / "actual_vs_predicted_yield.csv", index=False)

    # Charts
    plt.figure(figsize=(8, 5))
    plt.bar(crop_summary["Crop"], crop_summary["Total_Production_Tonnes"])
    plt.title("Total Crop Production by Crop")
    plt.xlabel("Crop")
    plt.ylabel("Production (tonnes)")
    save_chart("crop_production.png")

    plt.figure(figsize=(8, 5))
    plt.bar(region_summary["Region"], region_summary["Average_Yield_Tonnes_per_Hectare"])
    plt.title("Average Crop Yield by Region")
    plt.xlabel("Region")
    plt.ylabel("Average yield (tonnes/hectare)")
    plt.xticks(rotation=20)
    save_chart("regional_yield.png")

    plt.figure(figsize=(8, 5))
    plt.plot(year_summary["Year"], year_summary["Total_Production_Tonnes"], marker="o")
    plt.title("Total Crop Production by Year")
    plt.xlabel("Year")
    plt.ylabel("Production (tonnes)")
    save_chart("yearly_production.png")

    plt.figure(figsize=(8, 5))
    plt.scatter(df["Rainfall_mm"], df["Yield_Tonnes_per_Hectare"], alpha=0.75)
    plt.title("Rainfall vs Crop Yield")
    plt.xlabel("Rainfall (mm)")
    plt.ylabel("Yield (tonnes/hectare)")
    save_chart("rainfall_vs_yield.png")

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, predictions, alpha=0.8)
    lower_limit = min(y_test.min(), predictions.min())
    upper_limit = max(y_test.max(), predictions.max())
    plt.plot([lower_limit, upper_limit], [lower_limit, upper_limit], "--")
    plt.title("Actual vs Predicted Crop Yield")
    plt.xlabel("Actual yield (tonnes/hectare)")
    plt.ylabel("Predicted yield (tonnes/hectare)")
    save_chart("actual_vs_predicted_yield.png")

    print(f"\nAnalysis completed. Tables and charts saved in: {OUTPUT_DIR}")
    print("Reminder: Results are based on simulated educational data.")


def main():
    csv_path = locate_dataset()
    print(f"Using dataset: {csv_path}")
    data = load_and_prepare_data(csv_path)
    perform_analysis(data)


if __name__ == "__main__":
    main()
