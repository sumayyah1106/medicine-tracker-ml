import pandas as pd
import random

# Possible feature values
times_of_day = ["morning", "afternoon", "night"]
day_types = ["weekday", "weekend"]
medicine_types = ["antibiotic", "painkiller", "vitamin"]

data = []

# Generate 1000 synthetic logs
for _ in range(1000):
    time = random.choice(times_of_day)
    day = random.choice(day_types)
    med = random.choice(medicine_types)

    # past adherence history (between 0.4 and 1.0)
    past_adherence = round(random.uniform(0.4, 1.0), 2)

    # Higher adherence → less chance of missing
    if past_adherence > 0.7 and day == "weekday":
        missed = 0 if random.random() > 0.2 else 1
    else:
        missed = 1 if random.random() > 0.4 else 0

    data.append([time, day, med, past_adherence, missed])

# Create DataFrame
df = pd.DataFrame(data, columns=["time_of_day", "day_type", "medicine_type", "past_adherence", "missed"])

# Save to CSV
df.to_csv("medicine_logs.csv", index=False)

print("✅ Synthetic dataset saved as medicine_logs.csv")
