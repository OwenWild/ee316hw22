import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import fire
from preprocess import flatten_firebase_data, clean_dataframe, FEATURE_COLUMNS

MODEL_PATH = "swipe_auth_model.pkl"
MIN_SAMPLES_PER_USER = 2

def main():
    data = fire.data
    df = flatten_firebase_data(data)
    df = clean_dataframe(df)

    if df.empty:
        print("No usable swipe data found.")
        return

    print("Total samples:", len(df))
    print("\nSamples per user before filtering:")
    print(df["userID"].value_counts())

    counts = df["userID"].value_counts()
    valid_users = counts[counts >= MIN_SAMPLES_PER_USER].index
    df = df[df["userID"].isin(valid_users)].copy()

    print("\nSamples per user after filtering:")
    print(df["userID"].value_counts())

    if df["userID"].nunique() < 2:
        print("\nNeed at least 2 different users to train a real classifier.")
        return

    X = df[FEATURE_COLUMNS]
    y = df["userID"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)

    print(f"\nRandom Forest accuracy: {accuracy:.2f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    main()