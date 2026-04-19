from fastapi import FastAPI, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import uvicorn
import os

app = FastAPI(title="Heart Disease Prediction API")

# Setup CORS for frontend interactions
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Manage static directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
if not os.path.exists(STATIC_DIR):
    os.makedirs(STATIC_DIR)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Load compiled model
MODEL_PATH = os.path.join(BASE_DIR, 'model.pkl')
try:
    model = joblib.load(MODEL_PATH)
    print("Logistic Regression Model successfully loaded!")
except Exception as e:
    print("Warning: Model not found at", MODEL_PATH)
    model = None

@app.get("/", response_class=HTMLResponse)
async def index():
    # Direct access to the front-end layout
    file_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(file_path):
         return "<h2>Error: Front-end index.html not found in static folder!</h2>"
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict")
async def predict(request: Request):
    if not model:
        raise HTTPException(status_code=500, detail="Server Model Configuration Error: model.pkl missing.")
        
    try:
        # Extract pure JSON payload directly representing a single patient row
        data = await request.json()
        
        # Datatypes parsing (Ensuring boolean/nums are properly formatted for Pandas)
        for key in ['fbs', 'exang', 'after_covid']:
            if key in data:
                # convert string literals 'true'/'false' to booleans matching pandas expectations
                if isinstance(data[key], str):
                    data[key] = data[key].lower() == 'true'
                    
        for key in ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca']:
            if key in data and data[key] != '':
                data[key] = float(data[key])
            elif key in data and data[key] == '':
                 data[key] = None # Will be caught by median imputer pipeline securely
                 
        # Construct isolated dataframe
        df = pd.DataFrame([data])
        
        # Inference
        y_prob = model.predict_proba(df)[0][1] # Probability of Class '1' (Heart Disease)
        y_pred = model.predict(df)[0]
        
        return {
            "prediction": int(y_pred),
            "probability": round(y_prob * 100, 2),
            "status": "success",
            "message": "High Risk Detected" if y_pred == 1 else "Low Risk Detected"
        }
        
    except Exception as e:
        return {"status": "error", "message": f"Inference pipeline failed: {str(e)}"}

if __name__ == "__main__":
    # Target port from Render explicitly, defaulting to 10000 locally
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)
