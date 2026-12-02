import gzip
from tqdm import tqdm

gz_path = "/home/dtth/proj_paper/S2ORC_real/0000.gz"

count = 0
with gzip.open(gz_path, "rt", encoding="utf-8") as f:
   for _ in tqdm(f, desc="Counting papers"):
      count += 1

print(f"Total papers in {gz_path}: {count:,}")