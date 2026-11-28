import gzip
import os
import shutil
import subprocess
import sys

os.makedirs("/content/data", exist_ok=True)
for fn in ["val.csv", "test.csv"]:
    src = f"/content/{fn}"
    dst = f"/content/data/{fn}"
    if os.path.exists(src) and not os.path.exists(dst):
        shutil.move(src, dst)

if os.path.exists("/content/laws_de.csv.gz") and not os.path.exists("/content/data/laws_de.csv"):
    print("Decompressing laws_de.csv.gz ...")
    with gzip.open("/content/laws_de.csv.gz", "rb") as f_in, open("/content/data/laws_de.csv", "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)

print("GPU:", subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
).strip())

os.chdir("/content")
sys.path.insert(0, "/content")
import baseline_bge_m3_laws
baseline_bge_m3_laws.main()
