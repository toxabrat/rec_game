"""Pack the synthetic comparison into a browser view. No database or user data."""
import json
from pathlib import Path
from backend.catalog import BY_ID
from .compare import read

def build():
    result = read("results.json")
    data = {"profiles":read("profiles.json")["profiles"],"labels":read("holdout.json")["labels"],
            "catalog":{i:g["title"] for i,g in BY_ID.items()},"ceilings":result["ceilings"],
            "n":result["trials_per_profile"],"encoders":result["encoders"]}
    for scope in ("yandex",):
        data[scope] = {}
        for name,run in result[scope].items():
            data[scope][name] = {k:run[k] for k in ("precision_by_steps","median_ms","p95_ms","ndcg")}
            data[scope][name]["top"] = {p:v["top_by_steps"] for p,v in run["profiles"].items()}
    output = Path(__file__).resolve().parents[1] / "web/lab-data.js"
    output.write_text("const report = "+json.dumps(data,ensure_ascii=False,separators=(",",":"))+";\n")

if __name__=="__main__":
    build()
