import os
import hopsworks
from dotenv import load_dotenv

load_dotenv()

def get_fs():
    project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"), project=os.getenv("HOPSWORKS_PROJECT"))
    return project.get_feature_store()