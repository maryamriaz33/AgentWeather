import os
import hopsworks
from dotenv import load_dotenv

load_dotenv()
_project = None

def get_project():
    global _project
    if _project is None:
        _project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"), project=os.getenv("HOPSWORKS_PROJECT"))
    return _project

def get_fs():
    return get_project().get_feature_store()