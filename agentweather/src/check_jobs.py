"""Health check for the Hopsworks materialization jobs. Exit code 1 (so GitHub emails you) if a job is missing
or its last 3 runs all failed. One failed run among successful ones is normal on the free tier and is ignored."""
import os
import sys

from dotenv import load_dotenv
import hopsworks

load_dotenv()
GROUPS = [("raw_observations", None), ("weather_features", 3), ("weather_targets", 3), ("forecast_ledger", 1), ("agent_call_log", 1),
          ("alert_log", 1), ("weather_report_log", 1), ("drift_log", 1)]


def main():
    p = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"), project=os.getenv("HOPSWORKS_PROJECT"))
    fs = p.get_feature_store()
    bad = []
    for name, v in GROUPS:
        if v is None:                                   # raw_observations: newest version that exists (the pipeline bumps it by itself)
            v = max((x for x in range(3, 20) if _exists(fs, name, x)), default=3)
        try:
            job = fs.get_feature_group(name, version=v).materialization_job
        except Exception as e:
            print(f"PROBLEM {name} v{v}: no materialization job ({type(e).__name__})"); bad.append(name); continue
        try:
            runs = sorted(job.get_executions(), key=lambda x: x.submission_time)[-3:]
            states = [r.state for r in runs]
        except Exception:
            states = []
        print(f"ok      {name} v{v}: last runs {states}")
        if len(states) == 3 and all(s == "FAILED" for s in states):
            print(f"PROBLEM {name} v{v}: last 3 runs failed"); bad.append(name)
    if bad:
        print("Unhealthy:", ", ".join(bad)); sys.exit(1)
    print("All materialization jobs look healthy.")


def _exists(fs, name, v):
    try:
        return fs.get_feature_group(name, version=v) is not None
    except Exception:
        return False


if __name__ == "__main__":
    main()
