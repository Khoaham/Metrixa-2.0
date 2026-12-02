import os
import time
import json
import requests

DELAY = 1.2
BATCH_SIZE = 50
MAX_RETRIES = 5  # số lần retry tối đa nếu bị lỗi rate limit
MISSING_PATH = "/home/dtth/proj_paper/duck/data/missing_corpusid.json"  # <<=== file xuất missing

mapping = {}
true_mapping = {}
missing_dict = {}  # ✅ đổi từ list -> dict
invalid_rec = 0

def safe_post(url, headers, params, body, delay, retries=MAX_RETRIES):
    """
    Hàm tiện ích: Gửi request POST với cơ chế retry khi gặp rate limit hoặc lỗi tạm thời.
    """
    for attempt in range(retries):h
        try:
            resp = requests.post(url, headers=headers, params=params, json=body)
            # Nếu bị rate-limit (429), chờ lâu hơn rồi retry
            if resp.status_code == 429:
                wait_time = delay * (2 ** attempt)
                print(f"⚠️ Rate limit, chờ {wait_time:.1f}s rồi thử lại (lần {attempt + 1}/{retries})...")
                time.sleep(wait_time)
                continue

            # Nếu status != 200, có thể là lỗi khác
            if resp.status_code != 200:
                print(f"⚠️ Lỗi HTTP {resp.status_code}: {resp.text}")
                time.sleep(delay)
                continue

            return resp

        except requests.exceptions.RequestException as e:
            wait_time = delay * (2 ** attempt)
            print(f"❌ Lỗi kết nối: {e}. Thử lại sau {wait_time:.1f}s (lần {attempt + 1}/{retries})...")
            time.sleep(wait_time)

    print("❌ Quá số lần retry tối đa, bỏ qua batch này.")
    return None

def build_api_mapping(input_json_path: str,
                      output_mapping_path: str,
                      api_key: str,
                      chunk_size: int = BATCH_SIZE,
                      base_url: str = "https://api.semanticscholar.org/graph/v1/paper/batch",
                      delay: float = DELAY):
    """
    Xây dựng ánh xạ từ corpusid (S2ORC) sang paperId (Semantic Scholar API).
    """
    global mapping, invalid_rec

    with open(input_json_path, 'r', encoding='utf-8') as f:
        corpus = json.load(f)

    headers = {"x-api-key": api_key}
    all_ids = list(corpus.keys())
    total = len(all_ids)
    print(f"🔍 Tổng số corpus cần mapping: {total}")

    for i in range(0, total, chunk_size):
        batch_ids = all_ids[i:min(i + chunk_size, total)]
        id_refs = [f"CorpusId:{cid}" for cid in batch_ids]
        params = {"fields": "paperId,corpusId"}
        body = {"ids": id_refs}

        resp = safe_post(base_url, headers, params, body, delay)
        if resp is None:
            continue

        data = resp.json()
        for rec in data:
            if not rec:
                # print("Rec không hợp lệ!!")
                invalid_rec += 1
                continue
            
            paper_id = rec.get("paperId")
            corpus_id = rec.get("corpusId")
            if paper_id and corpus_id:
                mapping[str(corpus_id)] = str(paper_id)

        # print(f"✅ Batch {i // chunk_size + 1}: xử lý {len(batch_ids)} mục, tổng ánh xạ {len(mapping)}")
        time.sleep(delay)

    with open(output_mapping_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    print(f"\n🎯 Hoàn tất! Tổng cộng ánh xạ được {len(mapping)} paperId → corpusid.")

def enrich_corpus_with_s2api(
        input_json_path: str,
        output_json_path: str,
        api_key: str,
        fields_to_fetch: list,
        chunk_size: int = BATCH_SIZE,
        base_url: str = "https://api.semanticscholar.org/graph/v1/paper/batch",
        delay: float = DELAY,
        missing_output_path: str = MISSING_PATH, # <<=== thêm đường dẫn file xuất missing
    ):
    """
    Gọi API để bổ sung nhiều field khác nhau (authors, abstract, citations, ...).
    """
    global missing_dict, invalid_rec

    with open(input_json_path, 'r', encoding='utf-8') as f:
        corpus = json.load(f)

    headers = {"x-api-key": api_key}
    all_ids = list(corpus.keys())
    total = len(all_ids)
    print(f"🔍 Tổng số corpus cần truy vấn: {total}")

    for field_to_fetch in fields_to_fetch:
        print(f"\n🚀 Bắt đầu lấy field: {field_to_fetch}")

        for i in range(0, total, chunk_size):
            batch_ids = all_ids[i:min(i + chunk_size, total)]
            id_refs = [f"CorpusId:{cid}" for cid in batch_ids]

            params = {"fields": field_to_fetch}
            body = {"ids": id_refs}

            resp = safe_post(base_url, headers, params, body, delay)
            if resp is None:
                continue

            data = resp.json()

            for rec in data:
                if not rec:
                    print("Rec không hợp lệ!!")
                    continue
                
                paperid = rec.get("paperId")
                if paperid is None:
                    continue

                corpus_id = true_mapping.get(str(paperid))
                
                if corpus_id not in corpus:
                    print(f"⚠️ corpusId {corpus_id} không tồn tại trong dữ liệu đầu vào.")
                    original_data = corpus.get(str(corpus_id), {})
                    
                    missing_dict[str(corpus_id)] = {
                        str(corpus_id): original_data
                    }
                    continue

                fetched_value = rec.get(field_to_fetch, None)
                api_field_name = f"api_{field_to_fetch}"
                corpus[corpus_id][api_field_name] = fetched_value

            print(f"✅ Đã xử lý nhóm {i}-{i+len(batch_ids)-1}, tổng {len(batch_ids)} corpus.")
            time.sleep(delay)

        print("Đã xong field", field_to_fetch, "!!")

    print(f"\n📊 Tổng số corpusId bị thiếu: {len(missing_dict)}")

    if missing_output_path and missing_dict:
        print(f"💾 Ghi danh sách corpusId bị thiếu ra: {missing_output_path}")
        with open(missing_output_path, 'w', encoding='utf-8') as f:
            json.dump(missing_dict, f, indent=2, ensure_ascii=False)

    print("\n💾 Ghi dữ liệu ra file kết quả...")
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)

    print(f"🎯 Hoàn tất! File đã lưu tại: {output_json_path}")

if __name__ == "__main__":
    # cấu hình của bạn:
    INPUT_PATH = "/home/dtth/proj_paper/duck/data/infor_input.json"
    OUTPUT_PATH = "/home/dtth/proj_paper/duck/data/infor_output.json"
    OUTPUT_MAP = "/home/dtth/proj_paper/duck/data/mapping.json"
    API_KEY = "kUTNILOIk5BhPQNXrYif3vQqdxguwE46KM3tWYJ3"
    # FIELD = "authors"  # ví dụ trường muốn lấy
    FIELDS = [
    "paperId",
    "corpusId",
    "url",
    "title",
    "abstract",
    "venue",
    "publicationVenue",
    "referenceCount",
    "citationCount",
    "influentialCitationCount",
    "isOpenAccess",
    "openAccessPdf",
    "fieldsOfStudy",
    "s2FieldsOfStudy",
    "publicationTypes",
    "publicationDate",
    "journal",
    "citationStyles",
    "authors",
    "year"
    ]
    print("Bắt đầu làm việc !!")
    build_api_mapping(INPUT_PATH, OUTPUT_MAP, API_KEY)

    true_mapping = {v: k for k, v in mapping.items()}
    # print("Có:", true_mapping, " mapping")
    print("True mapping:", true_mapping)

    enrich_corpus_with_s2api(INPUT_PATH, OUTPUT_PATH, API_KEY, FIELDS)
    
    print("Số lượng Invalid_rec:", invalid_rec)