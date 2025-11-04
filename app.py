from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Constants
ACRES_TO_HECTARES = 0.404686  # Conversion factor

# Load and preprocess data
df = pd.read_csv("Updated_Crop_data.csv")
df = df.drop(columns=["Unnamed: 5"], errors="ignore")
df.rename(columns={
    "pH": "Soil_pH",
    "Nitrogen (kg/ha)": "Nitrogen",
    "Phosphorus (kg/ha)": "Phosphorus",
    "Potassium (kg/ha)": "Potassium"
}, inplace=True)

# Add synthetic weather data
np.random.seed(42)
df["Temperature"] = np.random.uniform(20, 35, len(df))
df["Humidity"] = np.random.uniform(40, 80, len(df))
df["Rainfall"] = np.random.uniform(50, 200, len(df))

# Encode crop labels
le = LabelEncoder()
df['Crop'] = le.fit_transform(df['Crop'])

# Train model
X = df[['Soil_pH', 'Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'Rainfall']]
y = df['Crop']
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Weather API
API_KEY = "2bc6e56e92b3253684420930d9eb188d"
BASE_URL = "https://api.openweathermap.org/data/2.5/forecast"

def get_weather_data(city):
    """Fetch weather data and return averages"""
    params = {"q": city, "units": "metric", "appid": API_KEY}
    try:
        response = requests.get(BASE_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        temps = [entry['main']['temp'] for entry in data['list']]
        humidities = [entry['main']['humidity'] for entry in data['list']]
        rainfalls = [entry['rain']['3h'] for entry in data['list'] if 'rain' in entry and '3h' in entry['rain']]
        
        return (
            np.mean(temps),       # Average temperature (°C)
            np.mean(humidities),   # Average humidity (%)
            np.sum(rainfalls)      # Total rainfall (mm)
        )
    except Exception as e:
        print(f"Weather API error: {e}")
        return None, None, None

# Crop data (per hectare)
fertilizer_data = {
    "Wheat": "Urea, DAP, Potash",
    "Rice": "Urea, SSP, MOP",
    "Maize": "Urea, DAP, Zinc Sulphate"
}

market_prices = {"Wheat": 20, "Rice": 25, "Maize": 18}  # Price per kg
cultivation_costs = {"Wheat": 30000, "Rice": 35000, "Maize": 25000}  # Cost per hectare
expected_yield = {"Wheat": 4000, "Rice": 5000, "Maize": 3000}  # kg per hectare

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    
    # Input validation
    try:
        city = data['city']
        land_area_acres = float(data['land_area'])
        soil_pH = float(data['soil_pH'])
        nitrogen = int(data['nitrogen'])
        phosphorus = int(data['phosphorus'])
        potassium = int(data['potassium'])
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {str(e)}"}), 400

    # Convert acres to hectares
    land_area_hectares = land_area_acres * ACRES_TO_HECTARES

    # Get weather data
    temp, humidity, rainfall = get_weather_data(city)
    if temp is None:
        return jsonify({"error": "Failed to fetch weather data"}), 500

    # Prepare input features
    input_features = [[soil_pH, nitrogen, phosphorus, potassium, temp, humidity, rainfall]]
    
    # Get probabilities for all crops
    probabilities = model.predict_proba(input_features)[0]
    crops = le.inverse_transform(range(len(probabilities)))
    
    # Combine crops with probabilities and sort
    crop_ranking = sorted(zip(crops, probabilities), 
                       key=lambda x: x[1], 
                       reverse=True)
    
    # Prepare top 3 recommendations
    recommendations = []
    for crop, prob in crop_ranking[:3]:
        cost = cultivation_costs.get(crop, 0) * land_area_hectares
        revenue = market_prices.get(crop, 0) * expected_yield.get(crop, 0) * land_area_hectares
        profit = revenue - cost
        
        recommendations.append({
            "crop": crop,
            "confidence": round(prob * 100, 2),  # as percentage
            "fertilizers": fertilizer_data.get(crop, "Not specified"),
            "estimated_cost": round(cost, 2),
            "estimated_revenue": round(revenue, 2),
            "estimated_profit": round(profit, 2),
            "weather_conditions": {
                "temperature": f"{round(temp, 1)}°C",
                "humidity": f"{round(humidity, 1)}%",
                "rainfall": f"{round(rainfall, 1)}mm"
            }
        })

    return jsonify({
        "status": "success",
        "land_area": {
            "acres": round(land_area_acres, 2),
            "hectares": round(land_area_hectares, 2)
        },
        "soil_conditions": {
            "pH": soil_pH,
            "nitrogen": f"{nitrogen} kg/ha",
            "phosphorus": f"{phosphorus} kg/ha",
            "potassium": f"{potassium} kg/ha"
        },
        "recommendations": recommendations
    })

if __name__ == '__main__':
    print("Starting server... Model trained successfully!")
    app.run(host='0.0.0.0', port=5000, debug=True)