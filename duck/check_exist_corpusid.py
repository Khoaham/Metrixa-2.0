import os
import gzip
import json

base_path = "/home/dtth/proj_paper/S2ORC_real"
START = 0
END = 508

# Danh sách corpusid cần tìm (string)
CORPUS_IDS = {
    "120453095",
    "136755287",
    "137154737",
    "135734303",
    "119998107",
    "121641438",
    "136670175",
    "125491216",
    "120787810",
    "124307137",
    "135876974",
    "126514814",
    "135503249",
    "135836431",
    "120929619",
    "117654194",
    "59488115",
    "125236915",
    "54681239",
    "135705558",
}

output_path = "/home/dtth/proj_paper/duck/not_important/found_corpusid.json"

found_papers = {}   # { corpusId_string : paper_json }

for idx in range(START, END + 1):
    shard = f"{idx:04d}"
    file_path = os.path.join(base_path, f"{shard}.gz")

    print(f"Đang duyệt shard {shard} ...")

    if not os.path.exists(file_path):
        print(f"  -> Không tìm thấy file {file_path}, bỏ qua.")
        continue

    with gzip.open(file_path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                paper = json.loads(line)
            except json.JSONDecodeError:
                continue

            cid = paper.get("corpusId") or paper.get("corpusid")

            if cid is None:
                continue

            cid_str = str(cid)

            if cid_str in CORPUS_IDS:
                print(f"Tìm thấy corpusId = {cid_str} trong shard {shard}")

                found_papers[cid_str] = paper

                # Nếu muốn dừng khi tất cả đã tìm thấy
                if len(found_papers) == len(CORPUS_IDS):
                    print("Đã tìm thấy toàn bộ corpusId cần thiết.")
                    break

    if len(found_papers) == len(CORPUS_IDS):
        break

# Xuất kết quả ra file JSON
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(found_papers, f, indent=2, ensure_ascii=False)

print(f"Đã lưu {len(found_papers)} corpusId vào file:\n  {output_path}")

if len(found_papers) == 0:
    print("Không tìm thấy corpusId nào.")