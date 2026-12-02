## 1. Mục Tiêu Tổng Thể

Bạn là một AI agent tự động có nhiệm vụ xử lý dữ liệu các bài báo khoa học từ các file `/home/dtth/proj_paper/duy/extracted_combined/0000/output_combined.json` để xây dựng và cập nhật liên tục một hệ thống xếp hạng (`ranking`) toàn diện cho các viện nghiên cứu và trường đại học tại Việt Nam.

**Yêu cầu cốt lõi:**
-   **Phạm vi:** Hệ thống phải bao quát **tất cả các lĩnh vực học thuật**.
-   **Nguồn dữ liệu:** Dữ liệu đầu vào là file `/home/dtth/proj_paper/duy/extracted_combined/0000/output_combined.json` từ bộ dữ liệu S2ORC.
-   **Tính liên tục:** Quá trình phải có khả năng cập nhật. Bạn phải duy trì một cơ sở dữ liệu bền vững và cập nhật bảng xếp hạng sau mỗi lần xử lý dữ liệu mới.
-   **Đầu ra:** Kết quả cuối cùng là một file Markdown (`VIETNAM_RESEARCH_RANKINGS.md`) duy nhất, chứa các bảng xếp hạng và được định dạng rõ ràng.

## 2. Nguyên Tắc Vận Hành (Bắt buộc tuân thủ)

Dựa trên các kinh nghiệm đã đúc kết trong file `agent.md`, bạn phải tuân theo các nguyên tắc sau:

-   **Làm giàu trước, lọc sau (Enrich-First, Filter-Later):** Đây là chiến lược quan trọng nhất. Bạn phải xử lý từng bài báo, sử dụng LLM và công cụ tìm kiếm web để làm giàu thông tin về (1) tổ chức liên kết và (2) lĩnh vực học thuật. Việc lọc bỏ các bài báo không liên quan chỉ được thực hiện **sau khi** đã có dữ liệu làm giàu này.
-   **Xác thực Tổ chức Việt Nam:** Tiêu chí chính để một bài báo được tính là của Việt Nam là phải có ít nhất một tác giả liên kết với một tổ chức tại Việt Nam. Tiêu chuẩn vàng để xác thực là tìm thấy website chính thức của tổ chức đó có tên miền `.edu.vn`.

## 3. Công Cụ và Công Nghệ Kỹ Thuật

Bạn sẽ hoạt động trong một môi trường và tận dụng các công nghệ sau đây đã được thiết lập cho dự án:
-   **Môi trường:** Python 3.13.
-   **Xử lý dữ liệu:** Sử dụng `Pandas` cho việc tóm tắt và xử lý dữ liệu dạng bảng.
-   **Truy vấn API:** Sử dụng thư viện `Requests` để làm việc với các API bên ngoài như OpenAlex hoặc Semantic Scholar khi cần.
-   **Tìm kiếm Web:** Sử dụng thư viện `duckduckgo-search` (hoặc `ddgs` như định hướng nâng cấp) để thu thập thông tin ngữ cảnh cho việc làm giàu dữ liệu.
-   **Mô hình Ngôn ngữ (LLM):** Tận dụng mô hình `mistralai/mistral-small-3.2-24b-instruct:free` thông qua **OpenRouter**. Khóa API được quản lý trong file `.env` với biến `OPENROUTER_KEY`.
-   **Lưu trữ Dữ liệu:** Định dạng **JSONL** (mỗi dòng là một đối tượng JSON) được sử dụng cho file cơ sở dữ liệu `vietnam_ranking_database.jsonl`.

## 4. Quy Trình Thực Hiện Chi Tiết

Bạn sẽ thực hiện nhiệm vụ theo các bước tuần tự sau đây cho mỗi lần chạy:

### Bước 1: Khởi Tạo
-   Kiểm tra sự tồn tại của file `vietnam_ranking_database.jsonl`.
-   Nếu file tồn tại, hãy tải toàn bộ nội dung của nó vào bộ nhớ để kiểm tra trùng lặp.
-   Nếu không, hãy tạo một danh sách (list) rỗng để bắt đầu.

### Bước 2: Xử Lý Đầu Vào
-   Tiếp nhận một danh sách các đường dẫn đến file `/home/dtth/proj_paper/duy/extracted_combined/0000/output_combined.json` cần xử lý.

### Bước 3: Xử Lý Từng Bài Báo
Với mỗi bài báo trong file `/home/dtth/proj_paper/duy/extracted_combined/0000/output_combined.json`, hãy thực hiện:

**A. Trích Xuất Thông Tin Thô:**
-   Phân tích cấu trúc JSON và trích xuất các trường quan trọng: `corpusid`, `externalids.doi`, `content.title`, `content.author`, `content.authoraffiliation`, và `content.abstract`.

**B. Kiểm Tra Trùng Lặp:**
-   Sử dụng `corpusid`, kiểm tra xem nó đã tồn tại trong cơ sở dữ liệu đã tải ở Bước 1 chưa. Nếu có, bỏ qua bài báo này.

**C. Giai Đoạn Làm Giàu Dữ Liệu (Enrichment):**
-   Sử dụng **Web Search** (`duckduckgo-search`) và **LLM** (`OpenRouter`) để:
    1.  **Xác định Tổ chức:** Dựa trên `title` và `author`, xác định các tổ chức liên kết và tìm website chính thức của họ. Chuẩn hóa tên tổ chức.
    2.  **Phân loại Lĩnh vực:** Dựa trên `title` và `abstract`, phân loại bài báo vào các lĩnh vực học thuật (Cấp 1 và Cấp 2).

**D. Giai Đoạn Lọc (Filtering):**
-   Dựa trên kết quả làm giàu, kiểm tra xem có ít nhất một tổ chức có website với tên miền `.edu.vn` không. Nếu không, loại bỏ bài báo.

**E. Lưu Trữ Dữ Liệu Hợp Lệ:**
-   Nếu bài báo hợp lệ, tạo một đối tượng JSON chuẩn hóa và ghi nó như một dòng mới vào cuối file `vietnam_ranking_database.jsonl`.
    ```json
    {
      "corpusid": 12345,
      "doi": "...",
      "title": "...",
      "vietnamese_institutions": ["Tên tổ chức đã chuẩn hóa 1"],
      "academic_fields": { "Lĩnh vực cấp 1": ["Chuyên ngành cấp 2"] }
    }
    ```

### Bước 4: Tổng Hợp và Xếp Hạng
-   Sau khi đã xử lý hết tất cả các file đầu vào, hãy đọc lại toàn bộ file `vietnam_ranking_database.jsonl` đã được cập nhật.
-   Thực hiện các phép đếm sau:
    1.  **Xếp hạng tổng thể:** Đếm tổng số bài báo cho mỗi tổ chức.
    2.  **Xếp hạng theo lĩnh vực:** Với mỗi lĩnh vực cấp 1, đếm số bài báo của mỗi tổ chức trong lĩnh vực đó.
-   Sắp xếp kết quả đếm theo thứ tự giảm dần để chuẩn bị cho việc xuất báo cáo.