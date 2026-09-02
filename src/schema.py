"""JSON schema for extracting one legal-document page via an LLM (vision).

See docs/data-schema.md (repo root) for a detailed, field-by-field explanation.
"""

from majors import MAJOR_NAMES

SCHEMA = {
    "type": "object",
    "properties": {
        "document": {
            "type": "object",
            "properties": {
                "document_number": {"type": "string", "description": "vd 1539/QĐ-ĐNT"},
                "issued_date": {"type": "string", "description": "YYYY-MM-DD"},
                "title": {"type": "string"},
                "issuing_body": {"type": "string"},
                "legal_basis": {
                    "type": "array",
                    "description": "Danh sách văn bản được dẫn chiếu trong phần 'Căn cứ ...' ở đầu quyết định",
                    "items": {
                        "type": "object",
                        "properties": {
                            "document_number": {"type": "string"},
                            "date": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["document_number", "date", "content"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["document_number", "issued_date", "title", "issuing_body", "legal_basis"],
            "additionalProperties": False,
        },
        "articles": {
            "type": "array",
            "description": "Chỉ các Điều xuất hiện TRÊN TRANG NÀY (trang có thể bắt đầu/kết thúc giữa chừng một Điều)",
            "items": {
                "type": "object",
                "properties": {
                    "chapter": {"type": ["string", "null"], "description": "Tên chương chứa Điều này, null nếu không có"},
                    "number": {"type": "integer", "description": "Số thứ tự Điều (phần số). Vd 'Điều 66a' -> 66 (xem number_suffix cho phần chữ 'a')"},
                    "number_suffix": {
                        "type": ["string", "null"],
                        "description": (
                            "Hậu tố chữ cái ngay sau số Điều, nếu có — thường gặp ở văn bản "
                            "sửa đổi/bổ sung hoặc văn bản hợp nhất khi chèn thêm 1 Điều mới "
                            "vào giữa mà không đánh số lại toàn bộ (vd 'Điều 66a', 'Điều "
                            "66b' -> number=66, number_suffix='a'/'b'). null nếu Điều chỉ "
                            "có số thuần túy, không có hậu tố."
                        ),
                    },
                    "title": {"type": ["string", "null"]},
                    "clauses": {
                        "type": "array",
                        "description": "Danh sách Khoản trong Điều này",
                        "items": {
                            "type": "object",
                            "properties": {
                                "number": {"type": ["string", "null"], "description": "số khoản, vd '1', '2' — CHỈ số/ký hiệu cấp Khoản, KHÔNG dùng cho Điểm (a, b, c... xem field 'points')"},
                                "content": {"type": "string"},
                                "points": {
                                    "type": "array",
                                    "description": (
                                        "Danh sách Điểm (a, b, c...) trực thuộc Khoản này, nếu "
                                        "có — LUÔN lồng Điểm vào ĐÚNG Khoản cha của nó ở đây, "
                                        "TUYỆT ĐỐI không tạo Khoản mới (không đặt letter vào "
                                        "field 'number' ở cấp Khoản). Mảng rỗng nếu Khoản này "
                                        "không chia thành Điểm."
                                    ),
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "letter": {"type": "string", "description": "Ký hiệu Điểm, vd 'a', 'b'"},
                                            "content": {"type": "string"},
                                        },
                                        "required": ["letter", "content"],
                                        "additionalProperties": False,
                                    },
                                },
                                "references": {
                                    "type": "array",
                                    "description": "Các cụm dẫn chiếu tới điều/khoản/văn bản khác xuất hiện trong nội dung khoản này (không tính các câu thay thế/sửa đổi/bãi bỏ — those go to 'supersedes')",
                                    "items": {"type": "string"},
                                },
                                "supersedes": {
                                    "type": "array",
                                    "description": (
                                        "Nếu khoản này nói văn bản/điều khoản đang soạn "
                                        "THAY THẾ, SỬA ĐỔI-BỔ SUNG, hoặc BÃI BỎ một văn "
                                        "bản/điều khoản khác đã ban hành trước đó (thường "
                                        "nằm ở Điều 'hiệu lực thi hành'), liệt kê từng sự "
                                        "kiện ở đây. Mảng rỗng nếu khoản này không nói về "
                                        "việc thay thế/sửa đổi/bãi bỏ văn bản nào."
                                    ),
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "action": {
                                                "type": "string",
                                                "enum": ["replaces", "amends", "repeals", "supersedes_for_cohort"],
                                                "description": "replaces=thay thế toàn bộ; amends=sửa đổi/bổ sung một phần; repeals=bãi bỏ; supersedes_for_cohort=thay thế CHỈ áp dụng cho khóa/nhóm sinh viên mới, khóa/nhóm cũ vẫn tiếp tục theo văn bản đích (khác 'replaces' — bản cũ KHÔNG hết hiệu lực hoàn toàn, chỉ thu hẹp phạm vi còn lại)",
                                            },
                                            "target_document_number": {"type": "string"},
                                            "target_date": {"type": ["string", "null"]},
                                            "target_scope": {
                                                "type": ["string", "null"],
                                                "description": "Phạm vi bị ảnh hưởng nếu chỉ 1 phần văn bản kia, vd 'Điều 5 Khoản 2'; null nếu ảnh hưởng toàn bộ văn bản",
                                            },
                                            "cohort_boundary": {
                                                "type": ["string", "null"],
                                                "description": "CHỈ điền khi action='supersedes_for_cohort': nguyên văn điều kiện khóa/nhóm phân định ranh giới giữa văn bản này và văn bản đích, vd 'áp dụng từ khóa 2023 trở đi; khóa 2019-2022 tiếp tục theo văn bản đích'. null cho các action khác.",
                                            },
                                        },
                                        "required": ["action", "target_document_number", "target_date", "target_scope", "cohort_boundary"],
                                        "additionalProperties": False,
                                    },
                                },
                                "applicability": {
                                    "type": ["object", "null"],
                                    "description": (
                                        "CHỈ điền nếu khoản này nói rõ phạm vi áp dụng theo "
                                        "KHÓA/THỜI GIAN khác với toàn bộ văn bản (vd 'áp dụng "
                                        "từ khóa 2021 trở đi', 'khóa trước 2021 áp dụng theo "
                                        "quy định cũ'). Đây KHÔNG phải quan hệ thay thế — "
                                        "nhiều quy định có thể cùng hiệu lực song song, mỗi "
                                        "bản áp dụng cho một nhóm khóa khác nhau. null nếu "
                                        "khoản này áp dụng chung, không có điều kiện khóa/thời "
                                        "gian riêng."
                                    ),
                                    "properties": {
                                        "scope_text": {"type": "string", "description": "Nguyên văn câu quy định phạm vi"},
                                        "applies_from": {"type": ["string", "null"], "description": "Khóa/năm bắt đầu áp dụng, nguyên văn, vd '2021'; null nếu không giới hạn đầu"},
                                        "applies_until": {"type": ["string", "null"], "description": "Khóa/năm cuối cùng áp dụng, nguyên văn, vd '2020'; null nếu không giới hạn cuối / còn hiệu lực"},
                                        "majors": {
                                            "type": "array",
                                            "description": (
                                                "Danh sách NGÀNH áp dụng RIÊNG cho khoản này (khác "
                                                "các ngành còn lại). Mảng RỖNG nếu áp dụng chung "
                                                "cho TẤT CẢ ngành — trường hợp phổ biến nhất. Chỉ "
                                                "dùng đúng tên trong danh sách ngành hợp lệ."
                                            ),
                                            "items": {"type": "string", "enum": MAJOR_NAMES},
                                        },
                                        "applies_from_year": {
                                            "type": ["integer", "null"],
                                            "description": (
                                                "Năm KHÓA bắt đầu áp dụng, quy về số nguyên để so "
                                                "sánh được. 'khóa 2023' -> 2023. 'năm học "
                                                "2023-2024' -> 2023 (năm học X-X+1 tương ứng khóa "
                                                "nhập học năm X). null nếu không quy đổi được về 1 "
                                                "khóa cụ thể."
                                            ),
                                        },
                                        "applies_until_year": {
                                            "type": ["integer", "null"],
                                            "description": (
                                                "Năm KHÓA cuối cùng áp dụng. QUAN TRỌNG — mặc "
                                                "định pháp lý: 1 quy định có hiệu lực cho tới "
                                                "khi bị thay thế/bãi bỏ, KHÔNG tự động hết hạn "
                                                "theo thời gian. CHỈ điền số khi có từ giới hạn "
                                                "cuối tường minh ('chỉ áp dụng khóa X', 'đến hết "
                                                "khóa X', 'khóa X trở về trước'). Câu chỉ nêu "
                                                "'áp dụng khóa X' không có từ giới hạn cuối => "
                                                "null, KHÔNG tự suy ra bằng applies_from_year."
                                            ),
                                        },
                                    },
                                    "required": ["scope_text", "applies_from", "applies_until", "majors", "applies_from_year", "applies_until_year"],
                                    "additionalProperties": False,
                                },
                            },
                            "required": ["number", "content", "points", "references", "supersedes", "applicability"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["chapter", "number", "number_suffix", "title", "clauses"],
                "additionalProperties": False,
            },
        },
        "batch_ends_inside_quote": {
            "type": "boolean",
            "description": (
                "true NẾU nội dung ở CUỐI TRANG CUỐI CÙNG trong lô ảnh này đang nằm "
                "giữa 1 đoạn trích dẫn nguyên văn còn mở ngoặc kép (\"...) chưa đóng — "
                "thường gặp ở văn bản SỬA ĐỔI, BỔ SUNG khi 1 Khoản trích nguyên văn "
                "toàn bộ 1 Điều bị thay thế (vd 'Sửa đổi, bổ sung Điều 9 như sau: "
                "\"Điều 9. ... 1. ... 2. ...') và đoạn trích đó DÀI, tràn ra ngoài lô "
                "ảnh này. Nếu true, các mục 1/2/3/a/b/c... xuất hiện ở ĐẦU LÔ ẢNH KẾ "
                "TIẾP là phần TIẾP TỤC của đoạn trích dẫn đó (thuộc content của Khoản "
                "đang mở quote), KHÔNG phải Khoản/Điểm mới. false nếu lô ảnh này không "
                "kết thúc giữa 1 đoạn trích dẫn nào (trường hợp phổ biến nhất)."
            ),
        },
        "possible_appendix_content_seen": {
            "type": "boolean",
            "description": (
                "true NẾU ít nhất 1 trang trong lô ảnh này có PHỤ LỤC/BẢNG/DANH SÁCH dày "
                "đặc (bảng điểm, bảng tiêu chuẩn theo ngành, danh mục hành vi vi phạm, "
                "bảng mức xử lý...) KHÔNG có tiêu đề 'Điều ...' riêng cho nó — bất kể nội "
                "dung đó đã được đưa vào 1 Điều tổng hợp theo hướng dẫn ở trên hay chưa. "
                "Dùng làm cảnh báo để rà soát downstream nếu cơ chế gộp Điều/ngữ cảnh "
                "không xử lý đúng qua nhiều lô ảnh. false nếu không trang nào trong lô "
                "này như vậy (trường hợp phổ biến nhất)."
            ),
        },
    },
    "required": ["document", "articles", "batch_ends_inside_quote", "possible_appendix_content_seen"],
    "additionalProperties": False,
}
