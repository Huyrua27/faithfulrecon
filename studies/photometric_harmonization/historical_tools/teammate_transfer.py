import json
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests

root = Path(os.environ["TEAM_SNAPSHOT"]).resolve()
def get(record):
    path = (root / record["path"]).resolve()
    assert path.is_relative_to(root)
    response = requests.get(record["url"], timeout=45)
    if response.status_code != 200 or len(response.content) != record["size"]:
        raise ValueError((path.name,response.status_code,len(response.content),record["size"]))
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_bytes(response.content)

with ThreadPoolExecutor(max_workers=5) as pool:
    list(pool.map(get,json.loads(sys.stdin.read().lstrip(chr(65279)))))
