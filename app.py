from flask import Flask, jsonify, render_template
import pandas as pd
import joblib

app = Flask(__name__)

# Load the pre-trained model and the sensor data
print("Loading model and data...")
model = joblib.load('anomaly_model.joblib')
sensor_data_df = pd.read_csv('sensor_data.csv', index_col=0, parse_dates=True)
print("Model and data loaded successfully.")

@app.route('/')
def home():
    """Serve the main dashboard page."""
    return render_template('index.html')

@app.route('/api/data')
def get_sensor_data():
    """API endpoint to get sensor data with anomaly predictions."""
    
    # Use the loaded model to make predictions
    # .predict() returns 1 for normal, -1 for anomaly
    predictions = model.predict(sensor_data_df[['sensor_value']])
    
    # .decision_function() gives a score (more negative = more anomalous)
    # We'll invert it to make it a "risk score" (higher = more anomalous)
    risk_scores = -1 * model.decision_function(sensor_data_df[['sensor_value']])
    
    # Add predictions and scores to the DataFrame
    results_df = sensor_data_df.copy()
    results_df['anomaly'] = predictions
    results_df['risk_score'] = risk_scores
    
    # Convert DataFrame to JSON format for the API
    # 'records' format is easy for JavaScript to parse
    json_data = results_df.reset_index().to_json(orient='records')
    
    return json_data

if __name__ == '__main__':
    app.run(debug=True)
