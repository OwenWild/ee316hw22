import pandas as pd
import fire

FEATURE_COLUMNS = [
    "strokeDuration",
    "midStrokeArea",
    "midStrokePressure",
    "directionEndToEnd",
    "averageDirection",
    "averageVelocity",
    "pairwiseVelocityPercentile",
    "startX",
    "stopX",
    "startY",
    "stopY"
]

def flatten_firebase_data(data):
    rows = []

    if not isinstance(data, dict):
        return pd.DataFrame()

    for top_user_id, swipes in data.items():
        if not isinstance(swipes, dict):
            continue

        for swipe_id, swipe_data in swipes.items():
            if not isinstance(swipe_data, dict):
                continue

            row = {
                "firebaseUserID": str(top_user_id),
                "swipeID": swipe_id,
                "userID": str(swipe_data.get("userID"))
            }

            for col in FEATURE_COLUMNS:
                row[col] = swipe_data.get(col)

            rows.append(row)

    return pd.DataFrame(rows)

def clean_dataframe(df):
    if df.empty:
        return df

    df = df.copy()

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=FEATURE_COLUMNS + ["userID"])
    df["userID"] = df["userID"].astype(str)

    return df

if __name__ == "__main__":
    data = fire.data
    df = flatten_firebase_data(data)
    df = clean_dataframe(df)

    print("Cleaned data:")
    print(df)

    print("\nNumber of rows:", len(df))
    if not df.empty:
        print("Users found:", df["userID"].unique())