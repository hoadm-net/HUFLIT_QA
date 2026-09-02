"""HUFLIT's official regular-training major catalog — used as the canonical list when
detecting major-scoped applicability (see detect_applicability.py) and when creating
:Major nodes in Neo4j (see load_neo4j.py). Source: the "CÁC NGÀNH XÉT TUYỂN" (admitted
majors) infographic on the 2026 admissions page (see src/fetch_admissions.py) —
includes the official 7-digit major code, unlike an earlier lookup that only had names,
no codes.

Update this catalog when HUFLIT opens/closes a major. Admissions data that CHANGES BY
YEAR (subject combinations, specializations...) does NOT belong here — that's dynamic
data, extracted by src/fetch_admissions.py and stored in a separate :AdmissionInfo node
per year.
"""

MAJORS = [
    {"name": "Ngôn ngữ Anh", "khoa": "Khoa Ngoại ngữ", "code": "7220201"},
    {"name": "Ngôn ngữ Trung Quốc", "khoa": "Khoa Ngoại ngữ", "code": "7220204"},
    {"name": "Công nghệ thông tin", "khoa": "Khoa Công nghệ thông tin", "code": "7480201"},
    {"name": "Thương mại điện tử", "khoa": "Khoa Công nghệ thông tin", "code": "7340122"},
    {"name": "Trí tuệ nhân tạo", "khoa": "Khoa Công nghệ thông tin", "code": "7480107"},
    {"name": "Kỹ thuật phần mềm", "khoa": "Khoa Công nghệ thông tin", "code": "7480103"},
    {"name": "Quan hệ quốc tế", "khoa": "Khoa Quan hệ quốc tế và Truyền thông", "code": "7310206"},
    {"name": "Quan hệ công chúng", "khoa": "Khoa Quan hệ quốc tế và Truyền thông", "code": "7320108"},
    {"name": "Truyền thông đa phương tiện", "khoa": "Khoa Quan hệ quốc tế và Truyền thông", "code": "7320104"},
    {"name": "Đông phương học", "khoa": "Khoa Ngôn ngữ & Văn hóa Phương Đông", "code": "7310608"},
    {"name": "Ngôn ngữ Hàn Quốc", "khoa": "Khoa Ngôn ngữ & Văn hóa Phương Đông", "code": "7220210"},
    {"name": "Ngôn ngữ Nhật", "khoa": "Khoa Ngôn ngữ & Văn hóa Phương Đông", "code": "7220209"},
    {"name": "Quản trị dịch vụ du lịch và lữ hành", "khoa": "Khoa Du lịch - Khách sạn", "code": "7810103"},
    {"name": "Quản trị khách sạn", "khoa": "Khoa Du lịch - Khách sạn", "code": "7810201"},
    {"name": "Luật", "khoa": "Khoa Luật", "code": "7380101"},
    {"name": "Luật kinh tế", "khoa": "Khoa Luật", "code": "7380107"},
    {"name": "Quản trị kinh doanh", "khoa": "Khoa Quản trị kinh doanh", "code": "7340101"},
    {"name": "Kinh doanh quốc tế", "khoa": "Khoa Quản trị kinh doanh", "code": "7340120"},
    {"name": "Logistics và Quản lý chuỗi cung ứng", "khoa": "Khoa Quản trị kinh doanh", "code": "7510605"},
    {"name": "Marketing", "khoa": "Khoa Quản trị kinh doanh", "code": "7340115"},
    {"name": "Tài chính - Ngân hàng", "khoa": "Khoa Kinh tế - Tài chính", "code": "7340201"},
    {"name": "Kế toán", "khoa": "Khoa Kinh tế - Tài chính", "code": "7340301"},
    {"name": "Kiểm toán", "khoa": "Khoa Kinh tế - Tài chính", "code": "7340302"},
]

MAJOR_NAMES = [m["name"] for m in MAJORS]
