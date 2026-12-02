import csv
import json

CSV_PATH = "/home/dtth/proj_paper/duy/openalex.csv"        # your CSV file
JSON_PATH = "filter_v1.json"         # your existing JSON file
OUTPUT_PATH = "/home/dtth/proj_paper/duy/filter_khoa.json"  # optional separate output file

# 1️⃣ Load existing JSON
with open(JSON_PATH, "r", encoding="utf-8") as f:
    filter_data = json.load(f)

# 2️⃣ Read all names from CSV
all_new_names = []
with open(CSV_PATH, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row["all_names"]:
            names = [n.strip() for n in row["all_names"].split(";") if n.strip()]
            all_new_names.extend(names)

# 3️⃣ Append the entire list as ONE category
filter_data.append(all_new_names)

# 4️⃣ Save back to JSON
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(filter_data, f, ensure_ascii=False, indent=2)

print(f"✅ Added {len(all_new_names)} names as one category to {OUTPUT_PATH}")