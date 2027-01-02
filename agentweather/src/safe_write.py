import time
import pandas as pd

def _norm(s, key):
    return pd.to_datetime(s, utc=True).astype("datetime64[ns, UTC]") if key == "timestamp" else s

def safe_insert(fg, df, key="timestamp", tries=3, wait=True, pause=45):
    """Insert rows, retrying a failed materialization job. Before every retry, rows that already landed are removed, so an existing key is never rewritten."""
    todo = df
    for attempt in range(1, tries + 1):
        try:
            fg.insert(todo, write_options={"wait_for_job": wait}); return True
        except Exception as e:
            print(f"[safe_insert] attempt {attempt}/{tries} failed on {fg.name}: {type(e).__name__}: {str(e)[:120]}")
            if attempt == tries: break
            time.sleep(pause)
            try:
                have = fg.read(); todo = todo[~_norm(todo[key], key).isin(_norm(have[key], key))]
            except Exception as e2:
                print("[safe_insert] could not re-check stored rows:", type(e2).__name__)
            if todo.empty:
                print("[safe_insert] rows are already stored, nothing left to write"); return True
    raise RuntimeError(f"insert into {fg.name} failed after {tries} attempts")
def soft_insert(fg, df, **kw):
    try:
        return safe_insert(fg, df, **kw)
    except Exception as e:
        print(f"WARNING: could not write {fg.name}, continuing: {str(e)[:150]}")
        return False