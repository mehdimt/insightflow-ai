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
