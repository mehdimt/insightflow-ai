from io import BytesIO
import math
import pandas as pd
import duckdb
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import StreamingResponse

app = FastAPI(title="InsightFlow AI")
LIMIT = 5 * 1024 * 1024

def profile(df):
    if df.empty or len(df.columns) > 100 or len(df) > 100000:
        raise HTTPException(422, "Dataset must contain 1–100000 rows and at most 100 columns")
    df = df.replace([float("inf"), float("-inf")], None)
    with duckdb.connect() as con:
        con.register("dataset", df)
        rows = con.execute("SELECT count(*) FROM dataset").fetchone()[0]
    return {"rows": rows, "duplicates": int(df.duplicated().sum()),
            "columns": [{"name": str(c), "type": str(df[c].dtype),
                         "missing": int(df[c].isna().sum())} for c in df.columns],
            "preview": df.head(50).astype(object).where(pd.notna(df.head(50)), None).to_dict("records"),
            "statistics": {str(c): {k: float(v) if pd.notna(v) and math.isfinite(v) else None
                            for k,v in df[c].describe().items()}
                           for c in df.select_dtypes(include="number").columns}}

@app.post("/api/profile")
async def upload(file: UploadFile):
    raw = await file.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise HTTPException(413, "File exceeds 5 MiB")
    name = (file.filename or "").lower()
    if not name.endswith(".csv"):
        raise HTTPException(415, "Only CSV is supported in this initial slice")
    try:
        df = pd.read_csv(BytesIO(raw), nrows=100001)
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(422, "Invalid CSV") from exc
    return profile(df)

@app.get("/api/demo")
def demo():
    return profile(pd.DataFrame({"month": ["Jan","Feb","Mar","Apr"], "sales": [120,150,135,180]}))
