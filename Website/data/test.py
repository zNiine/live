import pandas as pd

df = pd.read_csv("batters.csv")

kentucky = df[
    df["OPPONENT"].str.contains("Kentucky", case=False, na=False)
    | df["Team"].str.contains("Kentucky", case=False, na=False)
]

print("Total Kentucky-related rows:", len(kentucky))
print(kentucky["Season"].value_counts())

kentucky.to_csv("batters_kentucky_only.csv", index=False)
print("Saved Kentucky rows to batters_kentucky_only.csv")
