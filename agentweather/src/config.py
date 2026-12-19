import os
from dotenv import load_dotenv

load_dotenv()

CITY = "Karachi"
LAT, LON = 24.8607, 67.0011
OPENWEATHER_KEY = os.getenv("OPENWEATHER_KEY")
AQICN_TOKEN = os.getenv("AQICN_TOKEN")