import pandas as pd


def split_mm_dd(df: pd.DataFrame, col: str) -> pd.DataFrame:
    temp = df[col].str.split("-", expand=True)
    temp.columns = [col + "_Month", col + "_Day"]
    temp = temp.apply(pd.to_numeric, errors="coerce")
    return temp


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()

    # Gender → 0/1
    df["Gender_Encoded"] = df["Gender"].map({"Male": 1, "Female": 0})

    # Tenure missing → median
    df["Tenure"] = df["Tenure"].fillna(df["Tenure"].median())

    # Support Calls clean
    df["Support Calls"] = df["Support Calls"].replace("none", 0)
    df["Support Calls"] = pd.to_numeric(df["Support Calls"], errors="coerce")
    df["Support Calls"] = df["Support Calls"].fillna(df["Support Calls"].median()).astype(int)

    # Payment Delay
    df["Payment Delay"] = df["Payment Delay"].fillna(df["Payment Delay"].median()).astype(int)

    # Last Interaction
    df["Last Interaction"] = df["Last Interaction"].fillna(
        df["Last Interaction"].median()
    ).astype(int)

    # Status encoding
    df["Status_Encoded"] = df["Customer Status"].map({"active": 1, "inactive": 0})

    # Split date fields
    due = split_mm_dd(df, "Last Due Date")
    pay = split_mm_dd(df, "Last Payment Date")

    df = pd.concat([df.drop(columns=["Last Due Date", "Last Payment Date"]), due, pay], axis=1)

    # Avg spend feature
    df["AvgSpend"] = df["Total Spend"] / df["Tenure"]

    return df
