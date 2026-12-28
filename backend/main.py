from io import BytesIO
import math
import os
import uuid
import re
from pathlib import Path
from fastapi import Query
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
def upload(file: UploadFile):
    raw = file.file.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise HTTPException(413, "File exceeds 5 MiB")
    name = (file.filename or "").lower()
    if not name.endswith((".csv", ".xlsx")):
        raise HTTPException(415, "Use CSV or XLSX")
    try:
        df = (pd.read_excel(BytesIO(raw), nrows=100001) if name.endswith(".xlsx") else pd.read_csv(BytesIO(raw), nrows=100001))
    except (ValueError, UnicodeError, OSError) as exc:
        raise HTTPException(422, "Invalid CSV") from exc
    result = profile(df)
    result["id"] = store(df)
    return result

@app.get("/api/demo")
def demo():
    return profile(pd.DataFrame({"month": ["Jan","Feb","Mar","Apr"], "sales": [120,150,135,180]}))

# Local single-user storage; do not expose this service publicly without authentication.
ROOT = Path(os.environ.get("INSIGHTFLOW_DATA", "./data"))
def store(df):
    ROOT.mkdir(parents=True, exist_ok=True)
    key = uuid.uuid4().hex
    with duckdb.connect(str(ROOT / (key + ".duckdb"))) as con:
        con.register("incoming", df)
        con.execute("CREATE TABLE dataset AS SELECT * FROM incoming")
    return key

def load(key):
    if not re.fullmatch(r"[a-f0-9]{32}", key):
        raise HTTPException(404, "Dataset not found")
    path = ROOT / (key + ".duckdb")
    if not path.is_file():
        raise HTTPException(404, "Dataset not found")
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute("SELECT * FROM dataset").df()

@app.get("/api/datasets")
def datasets():
    return [{"id": p.stem} for p in sorted(ROOT.glob("*.duckdb")) if re.fullmatch(r"[a-f0-9]{32}", p.stem)]

@app.get("/api/datasets/{key}")
def retrieve(key: str):
    return {"id": key, **profile(load(key))}

@app.get("/api/datasets/{key}/rows")
def rows(key: str, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200), search: str = Query("", max_length=200)):
    if not re.fullmatch(r"[a-f0-9]{32}", key) or not (ROOT / (key + ".duckdb")).is_file():
        raise HTTPException(404, "Dataset not found")
    with duckdb.connect(str(ROOT / (key + ".duckdb")), read_only=True) as con:
        names = [r[0] for r in con.execute("DESCRIBE dataset").fetchall()]
        quote = lambda name: '"' + name.replace('"', '""') + '"'
        where = " WHERE " + " OR ".join("contains(lower(CAST(" + quote(n) + " AS VARCHAR)), lower(?))" for n in names) if search else ""
        args = [search] * len(names) if search else []
        total = con.execute("SELECT count(*) FROM dataset" + where, args).fetchone()[0]
        page = con.execute("SELECT * FROM dataset" + where + " ORDER BY rowid LIMIT ? OFFSET ?", args + [limit, offset]).df()
    page = page.replace([float("inf"), float("-inf")], None)
    return {"total": total, "rows": page.astype(object).where(pd.notna(page), None).to_dict("records")}

@app.get("/api/datasets/{key}/export")
def export(key: str):
    df = load(key)
    def safe(v):
        return "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v
    df = df.map(safe)
    df.columns = [safe(str(c)) for c in df.columns]
    return StreamingResponse(iter([df.to_csv(index=False)]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=dataset.csv"})

@app.get("/api/datasets/{key}/correlation")
def correlation(key: str, method: str = Query("pearson", pattern="^(pearson|spearman)$")):
    df = load(key).select_dtypes(include="number").replace([float("inf"), float("-inf")], float("nan"))
    if df.shape[1] > 30:
        raise HTTPException(422, "Correlation supports at most 30 numeric columns")
    matrix = df.corr(method=method, min_periods=3)
    valid = df.notna().astype("int64")
    return {"method": method, "columns": list(df.columns), "rows": len(df),
            "values": [[float(v) if pd.notna(v) and math.isfinite(v) else None for v in row] for row in matrix.to_numpy()],
            "counts": (valid.T @ valid).to_numpy().tolist()}

from predictive import Experiment, train

@app.post("/api/datasets/{key}/experiments")
def experiment(key: str, request: Experiment):
    return train(load(key), request)

from pydantic import BaseModel, Field

class AnalystQuestion(BaseModel):
    question: str = Field(min_length=1,max_length=300)

@app.post("/api/datasets/{key}/analyst")
def analyst(key: str, request: AnalystQuestion):
    df=load(key)
    q=request.question.strip().lower().rstrip("?")
    if q in ("summary","summarize dataset","summarize this dataset"):
        return {"answer":f"Dataset contains {len(df)} rows and {len(df.columns)} columns.","evidence":{"rows":len(df),"columns":len(df.columns),"duplicates":int(df.duplicated().sum())}}
    if q in ("missing values","show missing values","which columns have missing values"):
        return {"answer":"Missing observations by column.","evidence":{str(k):int(v) for k,v in df.isna().sum().items()}}
    for prefix,operation in [("highest ","max"),("lowest ","min"),("mean ","mean")]:
        if q.startswith(prefix):
            matches=[c for c in df.columns if str(c).lower()==q[len(prefix):]]
            if len(matches)!=1 or not pd.api.types.is_numeric_dtype(df[matches[0]]):
                raise HTTPException(422,"Select an unambiguous numeric column")
            values=df[matches[0]].replace([float("inf"),float("-inf")],float("nan")).dropna()
            value=float(getattr(values,operation)()) if len(values) else None
            return {"answer":f"{operation} of {matches[0]}","evidence":{"value":value,"valid_rows":len(values)}}
    raise HTTPException(422,"Unsupported question. Try summary, missing values, highest COLUMN, lowest COLUMN, or mean COLUMN.")
