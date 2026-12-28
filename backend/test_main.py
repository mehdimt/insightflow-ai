from fastapi.testclient import TestClient
from main import app
client = TestClient(app)

def test_profile():
    r = client.post("/api/profile", files={"file": ("sample.csv", b"a,b\n1,2\n1,2\n3,\n")})
    assert r.status_code == 200
    data = r.json()
    assert data["rows"] == 3
    assert data["duplicates"] == 1
    assert data["columns"][1]["missing"] == 1

def test_invalid_type():
    assert client.post("/api/profile", files={"file": ("a.exe", b"x")}).status_code == 415

def test_demo():
    assert client.get("/api/demo").json()["rows"] == 4

def test_persistence_search_export(tmp_path, monkeypatch):
    import main
    monkeypatch.setattr(main, "ROOT", tmp_path)
    raw = ("name,value\n" + "\n".join(f"row{i},{i}" for i in range(75))).encode()
    response = client.post("/api/profile", files={"file": ("sample.csv", raw)})
    assert response.status_code == 200
    key = response.json()["id"]
    assert client.get("/api/datasets").json() == [{"id": key}]
    assert client.get(f"/api/datasets/{key}").json()["rows"] == 75
    result = client.get(f"/api/datasets/{key}/rows", params={"search":"row74"}).json()
    assert result["total"] == 1
    assert result["rows"][0]["value"] == 74
    assert "row74,74" in client.get(f"/api/datasets/{key}/export").text

def test_invalid_dataset_id():
    assert client.get("/api/datasets/not-a-uuid").status_code == 404

def test_correlation_reference(tmp_path, monkeypatch):
    import main
    monkeypatch.setattr(main, "ROOT", tmp_path)
    response = client.post("/api/profile", files={"file": ("sample.csv", b"x,y,z\n1,2,5\n2,4,5\n3,6,5\n4,8,5\n")})
    assert response.status_code == 200
    key = response.json()["id"]
    for method in ("pearson", "spearman"):
        result = client.get(f"/api/datasets/{key}/correlation", params={"method":method}).json()
        assert abs(result["values"][0][1] - 1) < 1e-10
        assert result["values"][0][2] is None
        assert result["counts"][0][1] == 4
    assert client.get(f"/api/datasets/{key}/correlation?method=invalid").status_code == 422

def test_predictive_models(tmp_path, monkeypatch):
    import main
    monkeypatch.setattr(main, "ROOT", tmp_path)
    raw = ("x,y,label\n" + "\n".join(f"{i},{3*i+2},{'high' if i>=40 else 'low'}" for i in range(80))).encode()
    key = client.post("/api/profile",files={"file":("training.csv",raw)}).json()["id"]
    url = f"/api/datasets/{key}/experiments"
    for task,target,metric in [("regression","y","mae"),("classification","label","accuracy")]:
        response = client.post(url,json={"task":task,"target":target,"features":["x"]})
        assert response.status_code == 200
        result=response.json()
        assert result["train_rows"]==60 and result["test_rows"]==20
        model=result["results"][result["selected"]]["metrics"][metric]
        baseline=result["results"]["baseline"]["metrics"][metric]
        assert model < baseline if task=="regression" else model > baseline
    assert client.post(url,json={"task":"regression","target":"y","features":["y"]}).status_code==422
