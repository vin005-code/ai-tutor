"""Ask the sample questions against a running server and save the real outputs.

Upload samples/*.txt to the synced Drive folder, POST /sync-drive, then run:
    python scripts/sample_queries.py
"""
import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
URL = os.getenv("BASE_URL", "http://localhost:8000") + "/ask"
QUERIES = [
    {"query": "What is our refund policy?"},
    {"query": "What are our company policies on compliance?"},
    {"query": "How quickly must violations be reported?", "filters": {"file_names": ["compliance-sop.txt"]}},
    {"query": "What is the office dog policy?"},
]

blocks = ["# Sample queries and outputs\n"]
for body in QUERIES:
    r = requests.post(URL, json=body, headers={"X-API-Key": os.getenv("API_KEY", "")}, timeout=120)
    r.raise_for_status()
    blocks.append(f"Request:\n```json\n{json.dumps(body, indent=2)}\n```\nResponse:\n```json\n{json.dumps(r.json(), indent=2)}\n```\n")
Path("SAMPLES.md").write_text("\n".join(blocks), "utf-8")
print("Wrote SAMPLES.md")
