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
