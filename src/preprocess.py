import pandas as pd

def load_data():
    # Example simulated dataset (replace with DB export later)
    data = {
        "user_id": [1,1,1,2,2,2,3,3,3],
        "time_of_day": ["morning","night","afternoon",
                        "morning","night","afternoon",
                        "morning","night","afternoon"],
        "day_type": ["weekday","weekday","weekend",
                     "weekday","weekend","weekend",
                     "weekday","weekday","weekend"],
        "medicine_type": ["antibiotic","supplement","antibiotic",
                          "chronic","chronic","supplement",
                          "chronic","antibiotic","chronic"],
        "past_adherence": [0.9,0.5,0.7,0.6,0.4,0.8,0.95,0.7,0.3],
        "missed": [0,1,0,1,1,0,0,0,1]  # 0 = taken, 1 = missed
    }
    return pd.DataFrame(data)

def preprocess(df):
    df_proc = pd.get_dummies(df, columns=["time_of_day","day_type","medicine_type"])
    return df_proc

if __name__ == "__main__":
    df = load_data()
    df_proc = preprocess(df)
    df_proc.to_csv("data/processed.csv", index=False)
    print("✅ Data preprocessed and saved at data/processed.csv")
