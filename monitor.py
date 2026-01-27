import joblib
import pandas as pd

model = joblib.load("model.pkl")

new_data = pd.DataFrame({"cpu": [88]})  # simulate new value

prediction = model.predict(new_data)

if prediction[0] == -1:
    print("⚠ ALERT: CPU anomaly detected!")
else:
    print("✅ CPU is normal.")
