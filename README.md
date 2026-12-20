# Dự báo sớm điểm cuối kỳ môn Toán bằng Machine Learning

Đồ án xây dựng một ứng dụng web hỗ trợ dự đoán điểm môn Toán dựa trên hồ sơ học tập, điểm số các môn khác và thông tin nhân khẩu học của học sinh. Hệ thống sử dụng mô hình **Random Forest Regressor**, cung cấp dự đoán đơn lẻ, dự đoán hàng loạt từ Excel, quản lý lịch sử, giải thích kết quả bằng SHAP và huấn luyện lại có quản lý phiên bản mô hình.

Ứng dụng demo được xây dựng bằng **Streamlit**, dữ liệu huấn luyện xử lý bằng **Pandas/Scikit-learn**, dữ liệu lịch sử lưu bằng **PostgreSQL** và mô hình cùng metadata được quản lý bằng **Joblib/JSON**.

## 1. Mục tiêu và phạm vi

### Mục tiêu

- Phân tích dữ liệu thành tích học sinh.
- Xây dựng mô hình dự đoán điểm Toán liên tục.
- Cung cấp cảnh báo mức độ rủi ro học tập: **An toàn**, **Cần theo dõi**, **Nguy cơ cao**.
- Cho phép nhập từng học sinh hoặc tải file Excel để dự đoán hàng loạt.
- Lưu, xem, sửa và xóa lịch sử dự đoán.
- Giải thích ảnh hưởng của các đặc trưng đến từng kết quả dự đoán bằng SHAP.
- Huấn luyện lại mô hình khi có dữ liệu điểm Toán thực tế mới.
- Lưu trữ và chuyển đổi giữa các phiên bản mô hình đã huấn luyện.

### Phạm vi

Mô hình chỉ dùng làm công cụ hỗ trợ sớm. Kết quả dự đoán không thay thế đánh giá của giáo viên và kết quả có thể thay đổi khi dữ liệu đầu vào hoặc phân bố học sinh thay đổi.

## 2. Toàn cảnh pipeline

```mermaid
flowchart TD
    A[Thu thập dữ liệu học sinh] --> B[Khám phá và làm sạch dữ liệu]
    B --> C[Chuẩn hóa dữ liệu đầu vào]
    C --> D[Tạo đặc trưng mới]
    D --> E[Chia train/test]
    E --> F[Huấn luyện Random Forest]
    F --> G[Đánh giá mô hình]
    G --> H[Lưu mô hình và preprocessing]
    H --> I[Thiết kế giao diện Streamlit]
    I --> J[Dự đoán đơn lẻ]
    I --> K[Dự đoán hàng loạt Excel]
    J --> L[Tính sai số và cảnh báo rủi ro]
    K --> L
    L --> M[SHAP và lịch sử dự đoán]
    M --> N[PostgreSQL hoặc CSV dự phòng]
    M --> O[Thu thập điểm thực tế mới]
    O --> P[Huấn luyện lại và tạo phiên bản mới]
    P --> H
```

Pipeline của hệ thống gồm năm giai đoạn:

1. **Tiền xử lý dữ liệu**: làm sạch dữ liệu, chuẩn hóa kiểu dữ liệu, chuẩn hóa nghề nghiệp và mã hóa nhóm đặc trưng.
2. **Kỹ thuật đặc trưng**: tạo các tương tác môn học và các chỉ số tổng hợp.
3. **Huấn luyện mô hình**: chia dữ liệu, chuẩn hóa biến liên tục, huấn luyện Random Forest, đánh giá trên tập test giữ riêng.
4. **Triển khai mô hình**: lưu mô hình, preprocessing, dữ liệu huấn luyện và báo cáo thành từng phiên bản.
5. **Ứng dụng web**: dự đoán đơn lẻ/hàng loạt, lưu lịch sử, giải thích SHAP, quản lý phiên bản và huấn luyện lại.

## 3. Dữ liệu đầu vào

Dữ liệu gồm thông tin nhân khẩu học, thông tin gia đình, khu vực cư trú, nghề nghiệp cha/mẹ và điểm số các môn.

| Nhóm | Cột dữ liệu | Kiểu dữ liệu | Cách xử lý |
|---|---|---|---|
| Định danh | `STUDENT_ID` | Chuỗi | Làm sạch và dùng làm mã lịch sử |
| Học sinh | `AGE`, `GRADE`, `GENDER` | Số/Phân loại | Tuổi, khối lớp, giới tính |
| Gia đình | `FATHER_AGE`, `FATHER_JOB`, `MOTHER_AGE`, `MOTHER_JOB` | Số/Phân loại | Chuẩn hóa nghề nghiệp về nhóm chung |
| Khu vực | `RESIDENTIAL_AREA` | Phân loại | `Rural`, `Mountainous`, `Urban` |
| Điểm đầu vào | `CHEMISTRY`, `HISTORY`, `LITERATURE`, `BIOLOGY`, `ENGLISH`, `PHYSICS` | Số 0–10 | Kiểm tra phạm vi và điền median nếu thiếu |
| Điểm mục tiêu | `MATH` | Số 0–10 | Biến cần dự đoán |

Biến mục tiêu của mô hình là điểm `MATH`. Điểm Toán thực tế trong giao diện là dữ liệu tùy chọn để so sánh, tính sai số và làm dữ liệu huấn luyện mới.

## 4. Pipeline tiền xử lý

### 4.1. Làm sạch dữ liệu

- Loại bỏ hoặc kiểm tra dữ liệu không hợp lệ.
- Chuyển các cột số sang kiểu số.
- Kiểm tra điểm số trong khoảng $0 \leq x \leq 10$.
- Chuẩn hóa giới tính sang `M` hoặc `F`.
- Chuẩn hóa tên khu vực.
- Chuẩn hóa nghề nghiệp cha/mẹ thành các nhóm:
  - `Farmer` — nông, lâm, ngư nghiệp;
  - `Business` — kinh doanh;
  - `Worker` — lao động phổ thông;
  - `Others` — nghề nghiệp khác.

### 4.2. Điền dữ liệu thiếu

- Giá trị thiếu của các biến liên tục được thay bằng median tại thời điểm huấn luyện.
- Metadata median được lưu trong preprocessing để đảm bảo dữ liệu dự đoán sử dụng đúng quy trình của mô hình.

### 4.3. Chuẩn hóa dữ liệu

- Các biến liên tục được chuẩn hóa bằng `StandardScaler`.
- Giới tính được mã hóa nhị phân `M = 1`, `F = 0` trong quy trình đặc trưng triển khai.
- Khu vực cư trú và nghề nghiệp cha/mẹ được mã hóa dạng one-hot.
- Dữ liệu đầu ra được căn chỉnh theo đúng danh sách `feature_columns` đã lưu để tránh sai lệch đặc trưng.

### 4.4. Kỹ thuật đặc trưng

Ngoài các điểm môn gốc, hệ thống tạo các đặc trưng tổng hợp:

- `PHYSICS_CHEMISTRY_MULT`: tích điểm Vật lý × Hóa học;
- `PHYSICS_BIOLOGY_MULT`: tích điểm Vật lý × Sinh học;
- `SCIENCE_COMPLEX_INDEX`: chỉ số tổng hợp nhóm Khoa học Tự nhiên;
- `SCIENCE_SUM`: tổng điểm ba môn Khoa học Tự nhiên;
- `SCIENCE_AVG`: điểm trung bình ba môn Khoa học Tự nhiên;
- `HUMANITIES_AVG`: trung bình Lịch sử, Ngữ văn và Tiếng Anh;
- `ALL_OTHER_AVG`: trung bình sáu môn đầu vào;
- `SCIENCE_HUMANITIES_DIFF`: chênh lệch trung bình nhóm Khoa học Tự nhiên và nhóm khoa học xã hội/ngôn ngữ.

## 5. Huấn luyện mô hình

Notebook `VNStudentPerformance_Toan.ipynb` là nguồn pipeline huấn luyện ban đầu.

Quy trình huấn luyện:

1. Đọc dữ liệu gốc.
2. Tiền xử lý và tạo đặc trưng.
3. Chia dữ liệu thành tập huấn luyện và tập kiểm thử bằng `train_test_split`.
4. Huấn luyện `RandomForestRegressor`.
5. Dự đoán trên tập test.
6. Tính MAE, RMSE, $R^2$ và phân tích cross-validation.
7. Lưu mô hình và preprocessing.
8. Tạo file `clean_data.csv` để mô hình và ứng dụng web sử dụng.

Cấu hình Random Forest khi huấn luyện lại:

| Tham số | Giá trị |
|---|---:|
| `n_estimators` | 400 |
| `max_depth` | 15 |
| `min_samples_split` | 2 |
| `min_samples_leaf` | 1 |
| `max_features` | `sqrt` |
| `random_state` | 42 |
| `n_jobs` | -1 |

Mô hình được đánh giá bằng:

- **MAE** — Mean Absolute Error:

$$MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|$$

- **RMSE** — Root Mean Squared Error:

$$RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}$$

- **R²** — hệ số xác định:

$$R^2 = 1-\frac{\sum_i(y_i-\hat{y}_i)^2}{\sum_i(y_i-\bar{y})^2}$$

Tập test được giữ riêng trong quá trình đánh giá. Các phiên huấn luyện lưu đủ MAE, RMSE, R², số dòng train/test/tổng và thời gian tạo phiên.

## 6. Các artifact được lưu

Thư mục `model_pkl/` chứa artifact đang được ứng dụng sử dụng:

- `random_forest_model.pkl`: mô hình Random Forest hiện tại;
- `random_forest_preprocessing.pkl`: median, scaler, danh sách cột liên tục và danh sách đặc trưng.

Thư mục `model_versions/<phiên-bản>/` lưu:

- mô hình và preprocessing của phiên;
- dữ liệu huấn luyện gộp;
- dữ liệu sạch trước khi cập nhật;
- snapshot lịch sử dự đoán;
- báo cáo đánh giá;
- hash dữ liệu lịch sử dùng để phát hiện dữ liệu huấn luyện mới.

File `model_versions/model_versions.json` lưu manifest gồm:

- phiên mới nhất;
- thời gian tạo;
- MAE, RMSE, R²;
- danh sách các phiên trước;
- đường dẫn artifact;
- hash dữ liệu đã dùng để huấn luyện.

## 7. Pipeline dự đoán trên web

### 7.1. Dự đoán đơn lẻ

1. Người dùng nhập hoặc tra cứu mã học sinh.
2. Chọn tuổi, khối lớp, giới tính, khu vực, tuổi nghề nghiệp cha/mẹ.
3. Chọn loại điểm cần dự báo.
4. Nhập điểm 6 môn đã biết.
5. Có thể nhập điểm Toán thực tế để đối chiếu.
6. Hệ thống tạo vector đặc trưng giống quy trình huấn luyện.
7. Random Forest trả về điểm Toán dự đoán.
8. Hệ thống tính sai số tuyệt đối, độ chính xác tương đối và trạng thái rủi ro.
9. Kết quả được lưu vào lịch sử.

Công thức sai số và độ chính xác:

$$AbsoluteError = |Prediction-Actual|$$

$$RelativeAccuracy = \max(0, \min(100, 100 \times (1-AbsoluteError/Actual)))$$

### 7.2. Phân loại rủi ro Toán

Mức rủi ro kết hợp điểm thực tế và điểm dự đoán:

| Điều kiện | Trạng thái |
|---|---|
| Điểm >= 6.5 | An toàn |
| Điểm >= 5.0 và < 6.5 | Cần theo dõi |
| Điểm < 5.0 | Nguy cơ cao |

Nếu cả điểm thực tế và điểm dự đoán tồn tại, hệ thống trả trạng thái nghiêm trọng nhất của hai mức.

### 7.3. Dự đoán hàng loạt bằng Excel

Luồng xử lý Excel:

1. Người dùng tải file `.xlsx`.
2. Chọn loại điểm cần dự báo cho toàn bộ file.
3. Nhấn **Dự đoán toàn bộ dữ liệu**.
4. Hệ thống đọc và chuẩn hóa tên cột.
5. Kiểm tra cột bắt buộc, kiểu số, giới tính, khu vực và điểm trong khoảng 0–10.
6. Mỗi dòng hợp lệ được dự đoán.
7. Dòng lỗi được đánh dấu trong cột `batch_error`.
8. Kết quả được hiển thị trên giao diện và có thể tải xuống Excel.
9. Các dòng hợp lệ được lưu vào lịch sử dự đoán.

File Excel tối thiểu cần các cột:

```text
STUDENT_ID
AGE
GRADE
GENDER
RESIDENTIAL_AREA
FATHER_AGE
FATHER_JOB
MOTHER_AGE
MOTHER_JOB
CHEMISTRY
HISTORY
LITERATURE
BIOLOGY
ENGLISH
PHYSICS
MATH
```

Trong đó `MATH` là tùy chọn. Nếu không có, hệ thống vẫn dự đoán nhưng không tính sai số/độ chính xác tương đối.

## 8. Giải thích mô hình bằng SHAP

Ứng dụng dùng `shap.TreeExplainer` để giải thích kết quả Random Forest:

- **Base value**: mức điểm nền trung bình của mô hình.
- **Feature contribution**: mức thay đổi do từng đặc trưng đối với kết quả cá nhân.
- **Top feature importance**: năm đặc trưng ảnh hưởng toàn cục lớn nhất.
- **Narrative**: mô tả văn bản đóng góp dương/âm của các đặc trưng.

SHAP giúp người dùng hiểu mô hình phụ thuộc vào đặc trưng nào thay vì chỉ trả về một con số dự đoán.

## 9. Lịch sử và cơ sở dữ liệu

### Khi có `DATABASE_URL`

- Hệ thống kết nối PostgreSQL bằng thư viện `psycopg`.
- Bảng `public.prediction_history` lưu mỗi phiên dự đoán dưới dạng JSONB.
- Dữ liệu được cập nhật, thêm, sửa hoặc xóa theo `prediction_id`.
- File CSV được đồng bộ làm bản tạm để tương thích với quy trình huấn luyện và phiên bản.

### Khi không có `DATABASE_URL`

- Ứng dụng dùng `prediction_history.csv` để lưu lịch sử.
- Đây phù hợp cho chạy local nhưng không nên xem là lưu trữ bền vững trên Render hoặc dịch vụ có hệ thống tệp tạm thời.

Mỗi bản ghi lịch sử lưu thông tin hồ sơ, loại điểm, điểm đầu vào, điểm dự đoán, sai số, độ chính xác và trạng thái rủi ro.

## 10. Quản lý phiên bản và huấn luyện lại

Người dùng có thể:

- chọn một phiên mô hình trong danh sách dropdown;
- xem MAE, RMSE, R² và thời gian tạo của phiên;
- áp dụng phiên đã chọn cho dự đoán tiếp theo;
- huấn luyện lại khi lịch sử có dữ liệu điểm thực tế mới.

Khi bấm huấn luyện lại:

1. Ứng dụng đồng bộ lịch sử PostgreSQL về CSV nếu có cấu hình cơ sở dữ liệu.
2. Tính hash dữ liệu có điểm Toán thực tế.
3. So sánh hash với phiên đã huấn luyện gần nhất.
4. Nếu không có dữ liệu mới, thông báo không cần huấn luyện lại.
5. Ghép `clean_data.csv` với các dòng điểm thực tế hợp lệ trong lịch sử.
6. Loại trùng lặp và huấn luyện lại Random Forest.
7. Lưu `clean_data_with_history.csv`, mô hình, preprocessing, báo cáo và snapshot lịch sử.
8. Cập nhật manifest và làm mô hình mới trở thành phiên đang dùng.

## 11. Cấu trúc dự án

```text
.
├── app.py                         # Giao diện Streamlit và pipeline dự đoán
├── model_trainer.py               # Huấn luyện lại và quản lý phiên bản
├── history_storage.py             # Lưu lịch sử bằng PostgreSQL/CSV
├── ui_styles.py                   # Giao diện và header ứng dụng
├── VNStudentPerformance_Toan.ipynb # Khám phá dữ liệu và huấn luyện ban đầu
├── clean_data.csv                 # Dữ liệu sạch phục vụ huấn luyện
├── prediction_history.csv         # Bản lịch sử CSV dự phòng
├── requirements.txt               # Thư viện Python
├── render.yaml                    # Cấu hình triển khai Render
├── model_pkl/                     # Mô hình và preprocessing hiện tại
│   ├── random_forest_model.pkl
│   └── random_forest_preprocessing.pkl
└── model_versions/                 # Lưu trữ và manifest các phiên mô hình
    ├── model_versions.json
    └── rf_<yyyyMMdd_HHmmss>/
```

## 12. Chạy chương trình local

### Yêu cầu

- Python 3.12 hoặc phiên bản tương thích;
- môi trường ảo `.venv` khuyến nghị;
- các thư viện trong `requirements.txt`.

### Cài đặt và chạy

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Mở ứng dụng tại địa chỉ Streamlit hiển thị, mặc định thường là `http://localhost:8501`.

Nếu chạy notebook huấn luyện lại:

1. Mở `VNStudentPerformance_Toan.ipynb`.
2. Chọn kernel `.venv`.
3. Chạy các cell theo thứ tự.
4. Kiểm tra file trong `model_pkl/` và `clean_data.csv`.
5. Khởi động lại ứng dụng sau khi thay đổi artifact.

## 13. Triển khai lên Render

File `render.yaml` định nghĩa dịch vụ web:

- runtime: Python;
- build: `pip install -r requirements.txt`;
- start: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`;
- autoDeploy: bật;
- biến môi trường `DATABASE_URL` được nhập riêng.

Bước triển khai:

1. Đẩy mã nguồn lên GitHub.
2. Tạo Blueprint mới trên Render.
3. Kết nối repository.
4. Chọn nhánh mặc định.
5. Thêm `DATABASE_URL` nếu muốn lưu lịch sử PostgreSQL.
6. Chờ build và deploy hoàn tất.

Bản free của Render có thể ngủ khi không hoạt động và hệ thống tệp local có tính tạm thời. PostgreSQL được khuyến nghị để lưu lịch sử lâu dài.

## 14. Chuẩn bị dữ liệu Excel

Ví dụ một dòng dữ liệu:

| STUDENT_ID | AGE | GRADE | GENDER | RESIDENTIAL_AREA | FATHER_AGE | FATHER_JOB | MOTHER_AGE | MOTHER_JOB | CHEMISTRY | HISTORY | LITERATURE | BIOLOGY | ENGLISH | PHYSICS | MATH |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 99000020 | 15 | 10 | M | Urban | 58 | Small Business | 55 | Farmer | 7.4 | 8.9 | 8.0 | 8.6 | 8.4 | 8.2 | 7.9 |

Người dùng có thể tải file mẫu trực tiếp trong giao diện. Với khu vực và nghề nghiệp, hệ thống hỗ trợ cả tên tiếng Anh và tên tiếng Việt tương ứng.

## 15. Thư viện chính

| Thư viện | Vai trò |
|---|---|
| Streamlit | Giao diện web và điều khiển trạng thái |
| Pandas | Đọc, làm sạch và chuyển đổi dữ liệu |
| Scikit-learn | Train/test split, scaler, Random Forest, metric |
| Joblib | Lưu và tải mô hình/preprocessing |
| SHAP | Giải thích mô hình |
| OpenPyXL | Tạo và đọc file Excel |
| psycopg | Kết nối PostgreSQL |
| Matplotlib/Seaborn | Phân tích trực quan trong notebook |

## 16. Giới hạn và hướng phát triển

- Mô hình phụ thuộc vào chất lượng và đại diện của dữ liệu huấn luyện.
- Điểm dự đoán là liên tục và nên được kết hợp với đánh giá của giáo viên.
- Việc thêm dữ liệu sai lệch có thể làm mô hình mới kém chính xác hơn.
- Chưa áp dụng kiểm định dữ liệu nâng cao, fairness theo nhóm và audit log đầy đủ.
- Có thể mở rộng bằng
  - so sánh nhiều thuật toán;
  - cross-validation lồng nhau;
  - time-series theo từng kỳ học;
  - xác định khoảng tin cậy;
  - dashboard phân tích theo lớp/khu vực;
  - phân quyền và audit log;
  - backup PostgreSQL tự động.

## 17. Quyền riêng tư

Không đặt `DATABASE_URL`, mật khẩu hoặc thông tin kết nối vào mã nguồn hoặc Git. Chỉ lưu dữ liệu học sinh khi có quyền và nên áp dụng các biện pháp bảo vệ truy cập, ẩn danh hóa khi phân tích và xóa dữ liệu theo quy định tổ chức.
