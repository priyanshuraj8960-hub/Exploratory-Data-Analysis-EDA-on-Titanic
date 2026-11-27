"""
Project 01: Exploratory Data Analysis (EDA) on the Titanic Dataset
-----------------------------------------------------------------
Research Questions:
1. Did female passengers survive at a higher rate than male passengers?
2. Did passenger ticket class (pclass) affect survival rates?
3. How did survival rates vary across age bands?
"""

import pandas as pd
import seaborn as sns


def main() -> None:
    # ==========================================
    # 1. Load & Inspect the Dataset
    # ==========================================
    df = sns.load_dataset("titanic")

    print("Dataset Shape (rows, columns):", df.shape)
    print("\n--- First 5 Rows (df.head()) ---")
    print(df.head())

    print("\n--- DataFrame Info (df.info()) ---")
    print(df.info())

    print("\n--- Statistical Summary: Numeric Columns (df.describe()) ---")
    print(df.describe())

    print("\n--- Statistical Summary: Object / Category Columns ---")
    print(df.describe(include=["object", "category"]))

    # ==========================================
    # 2. Missing Values Inspection & Cleaning
    # ==========================================
    print("\n--- Missing Values BEFORE Cleaning ---")
    print(df.isna().sum())

    # Fill 'age' using the group median for (pclass, sex)
    # Reason: Passenger age is skewed; conditioning on ticket class and sex
    # preserves realistic group-level age distributions without over-smoothing.
    df["age"] = df["age"].fillna(
        df.groupby(["pclass", "sex"])["age"].transform("median")
    )

    # Fill 'embarked' (and 'embark_town' if present) with the mode
    # Reason: Only a small number of embarkation entries are missing, so mode
    # imputation retains those rows with minimal distortion.
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
    if "embark_town" in df.columns:
        df["embark_town"] = df["embark_town"].fillna(df["embark_town"].mode()[0])

    # Drop 'deck'
    # Reason: Most rows lack a recorded deck value, making reliable imputation
    # difficult without introducing heavy guesswork.
    df = df.drop(columns=["deck"])

    print("\n--- Missing Values AFTER Cleaning ---")
    print(df.isna().sum())

    # ==========================================
    # 3. Duplicates & Data Type Verification
    # ==========================================
    duplicate_rows = int(df.duplicated().sum())
    print("\nDuplicate Rows Count:", duplicate_rows)

    # Convert key categorical fields to pandas 'category' dtype
    categorical_cols = ["pclass", "sex", "embarked"]
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")

    print("\n--- Data Types for Key Columns ---")
    print(df[["survived", "pclass", "sex", "age", "fare", "embarked"]].dtypes)

    # ==========================================
    # 4. Grouping & Aggregation Analysis
    # ==========================================
    # A. Survival rate by sex
    by_sex = (
        df.groupby("sex", observed=False)["survived"]
        .agg(total_passengers="count", survivors="sum", survival_rate="mean")
        .assign(survival_pct=lambda x: (x["survival_rate"] * 100).round(2))
        .sort_values("survival_pct", ascending=False)
    )
    print("\n--- Survival Rate by Sex ---")
    print(by_sex)

    # B. Survival rate by ticket class
    by_class = (
        df.groupby("pclass", observed=False)["survived"]
        .agg(total_passengers="count", survivors="sum", survival_rate="mean")
        .assign(survival_pct=lambda x: (x["survival_rate"] * 100).round(2))
        .sort_values("survival_pct", ascending=False)
    )
    print("\n--- Survival Rate by Ticket Class (pclass) ---")
    print(by_class)

    # C. Survival rate by age band
    age_bins = [0, 12, 18, 40, 60, 100]
    age_labels = ["Child", "Teen", "Adult", "Middle-aged", "Senior"]
    df["age_band"] = pd.cut(
        df["age"], bins=age_bins, labels=age_labels, include_lowest=True
    )

    by_age = (
        df.groupby("age_band", observed=False)["survived"]
        .agg(total_passengers="count", survivors="sum", survival_rate="mean")
        .assign(survival_pct=lambda x: (x["survival_rate"] * 100).round(2))
        .sort_values("survival_pct", ascending=False)
    )
    print("\n--- Survival Rate by Age Band ---")
    print(by_age)

    # D. Combined breakdown by sex and ticket class
    by_sex_class = (
        df.groupby(["sex", "pclass"], observed=False)["survived"]
        .agg(total_passengers="count", survivors="sum", survival_rate="mean")
        .assign(survival_pct=lambda x: (x["survival_rate"] * 100).round(2))
    )
    print("\n--- Survival Rate by Sex & Ticket Class ---")
    print(by_sex_class)

    # ==========================================
    # 5. Summary Answers
    # ==========================================
    female_pct = by_sex.loc["female", "survival_pct"]
    male_pct = by_sex.loc["male", "survival_pct"]
    c1_pct = by_class.loc[1, "survival_pct"]
    c2_pct = by_class.loc[2, "survival_pct"]
    c3_pct = by_class.loc[3, "survival_pct"]
    child_pct = by_age.loc["Child", "survival_pct"]

    print("\n--- Key Findings Summary ---")
    print(
        f"1. Sex: Female passengers survived at {female_pct}% compared to "
        f"{male_pct}% for male passengers."
    )
    print(
        f"2. Ticket Class: 1st class had a {c1_pct}% survival rate, followed by "
        f"2nd class at {c2_pct}% and 3rd class at {c3_pct}%."
    )
    print(
        f"3. Age Band: Children (ages 0-12) had a {child_pct}% survival rate "
        f"after group-median age imputation."
    )


if __name__ == "__main__":
    main()