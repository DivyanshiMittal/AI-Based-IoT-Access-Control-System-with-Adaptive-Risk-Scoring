import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib

print("Starting model training...")

# 1. Generate sample time-series data
# Create a normal sine wave
time_index = pd.date_range(start='2024-01-01', periods=500, freq='H')
data = np.sin(np.linspace(0, 8 * np.pi, 500)) + np.random.normal(0, 0.2, 500)

# 2. Introduce some anomalies
# These are clear spikes that the model should catch
data[100] = data[100] + 3.0
data[250] = data[250] - 2.5
data[400] = data[400] + 4.0

# Create a DataFrame
df = pd.DataFrame(data, index=time_index, columns=['sensor_value'])

# 3. Train the AI model (IsolationForest)
# 'contamination' is the expected proportion of outliers in the data
model = IsolationForest(contamination=0.01, random_state=42)
model.fit(df[['sensor_value']])

# 4. Save the trained model
# This is the file our Flask app will load
joblib.dump(model, 'anomaly_model.joblib')

# 5. Save the sample data
# The Flask app will also load this to serve to the frontend
df.to_csv('sensor_data.csv')

print("Model training complete. 'anomaly_model.joblib' and 'sensor_data.csv' saved.")
