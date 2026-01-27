import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib

data = pd.read_csv("data.csv")

model = IsolationForest(contamination=0.2)
model.fit(data)

joblib.dump(model, "model.pkl")
print("Model trained and saved.")
