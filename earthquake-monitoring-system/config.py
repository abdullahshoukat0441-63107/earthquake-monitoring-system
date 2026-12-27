import os
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv(
    "API_URL",
    "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson",
)

DATA_FOLDER = os.getenv("DATA_FOLDER", "data")
CHARTS_FOLDER = os.getenv("CHARTS_FOLDER", "charts")

RAW_JSON_FILE = os.getenv("RAW_JSON_FILE", "data/raw_earthquakes.json")    
CLEAN_CSV_FILE = os.getenv("CLEAN_CSV_FILE", "data/earthquakes_clean.csv") 
WEB_DATA_FILE = os.getenv("WEB_DATA_FILE", "web/data/earthquakes.json")   
MODEL_FILE = os.getenv("MODEL_FILE", "model/earthquake_model.joblib")     
ML_RESULTS_FILE = os.getenv("ML_RESULTS_FILE", "data/ml_results.json")    

TORCH_MODEL_FILE = os.getenv("TORCH_MODEL_FILE", "model/earthquake_net.pt")   
TORCH_RESULTS_FILE = os.getenv("TORCH_RESULTS_FILE", "data/torch_results.json")  
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")    
