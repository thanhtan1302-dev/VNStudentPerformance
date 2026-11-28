<div align="center">

# 🎓 Hệ thống dự báo điểm cuối kỳ

### Mô phỏng kết quả học tập bằng Random Forest Regression

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org)
[![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Bootstrap-like](https://img.shields.io/badge/Web-HTML%20%7C%20CSS%20%7C%20JS-7952B3?style=for-the-badge)](https://developer.mozilla.org)

**Ứng dụng dự báo điểm cuối kỳ của 7 môn học**

[Demo trực tiếp](https://thanhtan1302-dev.github.io/VNStudentPerformance/) · [Báo cáo đồ án](./Đồ%20án%20-%20Dự%20báo%20sớm%20điểm%20cuối%20kỳ.pdf) · [Notebook phân tích](./VNStudentPerformance_281126.ipynb)

</div>

> [!IMPORTANT]
> Đây là mô hình hỗ trợ học tập và dự báo tham khảo. Kết quả không thay thế đánh giá chính thức của nhà trường.

## 📸 Giao diện ứng dụng

<p align="center">
  <img src="./assets/preview.png" alt="Giao diện phần mềm dự báo điểm cuối kỳ" width="100%">
</p>

## 📌 Mục lục

- [Giới thiệu](#giới-thiệu)
- [Tính năng](#tính-năng)
- [Công nghệ sử dụng](#công-nghệ-sử-dụng)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Cài đặt và chạy](#cài-đặt-và-chạy)
- [Hướng dẫn sử dụng](#hướng-dẫn-sử-dụng)
- [API dự đoán](#api-dự-đoán)
- [Xử lý lỗi](#xử-lý-lỗi)

## Giới thiệu

Đồ án xây dựng phần mềm mô phỏng dự báo điểm cuối kỳ của học sinh dựa trên **7 mô hình Random Forest Regression**. Người dùng nhập thông tin học sinh, gia đình và điểm hiện tại để nhận điểm dự báo cho:

| Tự nhiên | Xã hội |
|---|---|
| Toán, Vật lý, Hóa học, Sinh học | Ngữ văn, Lịch sử, Tiếng Anh |

Sau dự báo, người dùng có thể nhập điểm thực tế để xem sai số từng môn, MAE và độ chính xác ước tính.

## Tính năng

- ✅ Dự báo điểm 7 môn cùng lúc
- ✅ Chuẩn hóa dữ liệu bằng scaler riêng cho từng mô hình
- ✅ Giới hạn kết quả trong thang điểm 0–10
- ✅ Đối chiếu điểm dự báo với điểm thực tế
- ✅ Tính sai lệch, MAE và độ chính xác theo từng môn
- ✅ Giao diện tối giản, dễ sử dụng trên máy tính

---

## Công nghệ sử dụng

- **Backend:** Python, Flask
- **Mô hình học máy:** Scikit-learn, Random Forest Regressor
- **Xử lý dữ liệu:** Pandas, NumPy
- **Lưu trữ mô hình:** Joblib (`.pkl`)
- **Giao diện:** HTML5, CSS3, JavaScript
- **Môi trường notebook:** Jupyter Notebook

Các thư viện Python được khai báo trong `requirements.txt`.

---

## 2. Cấu trúc toàn bộ đồ án

```text
Demo/
├── app.py                                  # Máy chủ Flask và API dự đoán
├── app.js                                  # Xử lý form, gọi API và biểu đồ sai số
├── index.html                              # Giao diện phần mềm mô phỏng
├── styles.css                              # Giao diện và bố cục responsive
├── create_scaler.py                        # Tiện ích tạo scaler cho mô hình Toán
├── requirements.txt                        # Danh sách thư viện Python
├── README.md                               # Tài liệu hướng dẫn đồ án
│
├── VNStudentPerformance_281126.ipynb      # Notebook tiền xử lý, huấn luyện và đánh giá
├── VN Student Performance.xlsx             # Tập dữ liệu huấn luyện gốc
├── VN Student Performance - Test.xlsx      # Tập dữ liệu dùng để kiểm thử
│
├── model/                                  # Các mô hình Random Forest đã huấn luyện
│   ├── random_forest_model.pkl             # Mô hình dự đoán điểm Toán
│   ├── random_forest_literature_model.pkl # Mô hình dự đoán điểm Ngữ văn
│   ├── random_forest_physics_model.pkl     # Mô hình dự đoán điểm Vật lý
│   ├── random_forest_chemistry_model.pkl   # Mô hình dự đoán điểm Hóa học
│   ├── random_forest_biology_model.pkl     # Mô hình dự đoán điểm Sinh học
│   ├── random_forest_history_model.pkl     # Mô hình dự đoán điểm Lịch sử
│   └── random_forest_english_model.pkl     # Mô hình dự đoán điểm Tiếng Anh
│
├── scaler/                                 # Các scaler tương ứng với từng mô hình
│   ├── scaler.pkl
│   ├── scaler_literature.pkl
│   ├── scaler_physics.pkl
│   ├── scaler_chemistry.pkl
│   ├── scaler_biology.pkl
│   ├── scaler_history.pkl
│   └── scaler_english.pkl
│
├── .venv/                                  # Môi trường ảo Python (nếu đã tạo)
├── Code.docx                               # Tài liệu liên quan đến mã nguồn
├── Đồ án - Dự báo sớm điểm cuối kỳ.docx    # Nội dung báo cáo Word
└── Đồ án - Dự báo sớm điểm cuối kỳ.pdf     # Phiên bản báo cáo PDF
```

### Vai trò của các thành phần

- `VNStudentPerformance_281126.ipynb`: thí nghiệm dữ liệu, phân tích thống kê, tiền xử lý đặc trưng, huấn luyện mô hình và đánh giá kết quả.
- `model/*.pkl`: mô hình hồi quy Random Forest riêng cho từng môn học.
- `scaler/*.pkl`: chuẩn hóa các đặc trưng liên tục để mô hình nhận đầu vào phù hợp.
- `app.py`: tải mô hình/scaler, tạo đặc trưng đầu vào và cung cấp API dự đoán.
- `index.html`, `styles.css`, `app.js`: giao diện nhập dữ liệu, hiển thị kết quả và phân tích sai số.

---

## 3. Luồng xử lý của hệ thống

```text
Người dùng nhập dữ liệu
        ↓
Giao diện kiểm tra dữ liệu trong index.html/app.js
        ↓
Gửi yêu cầu POST đến /api/predict
        ↓
app.py tạo các đặc trưng và mã hóa dữ liệu phân loại
        ↓
Áp dụng scaler tương ứng với từng mô hình
        ↓
7 mô hình Random Forest dự đoán 7 môn học
        ↓
Giới hạn kết quả trong khoảng từ 0 đến 10
        ↓
Hiển thị kết quả và cho phép đối chiếu điểm thực tế
```

### Các đặc trưng đầu vào

Dữ liệu người dùng được đưa vào mô hình gồm:

- Tuổi học sinh
- Lớp (`10`, `11`, `12`)
- Giới tính
- Vùng cư trú
- Tuổi bố và tuổi mẹ
- Nghề nghiệp bố và mẹ
- Điểm hiện tại của 7 môn:
  - MATH: Toán
  - LITERATURE: Ngữ văn
  - PHYSICS: Vật lý
  - CHEMISTRY: Hóa học
  - BIOLOGY: Sinh học
  - HISTORY: Lịch sử
  - ENGLISH: Tiếng Anh

Ngoài ra, hệ thống tạo các đặc trưng phái sinh như trung bình tổ hợp khoa học, trung bình tổ hợp xã hội, tích điểm giữa các môn và các chỉ số phức hợp.

---

## 4. Yêu cầu hệ thống

- Windows 10/11
- Python 3.10 trở lên (khuyến nghị Python 3.11)
- Trình duyệt Chrome, Edge hoặc Firefox
- Không bắt buộc có GPU

Phiên bản scikit-learn trong `requirements.txt` đã được cố định ở `1.6.1` để tương thích với các tệp mô hình `.pkl`.

---

## 5. Hướng dẫn cài đặt

### Bước 1: Mở thư mục đồ án

Mở thư mục `Demo` bằng Visual Studio Code hoặc Terminal.

### Bước 2: Tạo môi trường ảo Python

Trong PowerShell:

```powershell
cd "G:\Thanh Tan\VB2 (TTNT)\HK1-2027\Đồ án\Demo"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu Windows chặn lệnh kích hoạt môi trường, chạy PowerShell với quyền quản trị và thực hiện:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Bước 3: Cài thư viện

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Bước 4: Kiểm tra thư mục mô hình

Trước khi chạy, thư mục `model` và `scaler` phải chứa đầy đủ 7 mô hình và 7 scaler tương ứng như cấu trúc ở mục 2.

---

## 6. Hướng dẫn chạy phần mềm mô phỏng

### Cách 1: Chạy bằng PowerShell

Tại thư mục đồ án:

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Khi khởi động thành công, trình duyệt truy cập:

```text
http://127.0.0.1:5000
```

Nhấn `Ctrl + C` trong Terminal để dừng máy chủ.

### Cách 2: Chạy bằng Visual Studio Code

1. Mở file `app.py`.
2. Chọn môi trường Python trong thư mục `.venv`.
3. Nhấn nút **Run Python File** hoặc chạy lệnh:

```powershell
python app.py
```

4. Mở `http://127.0.0.1:5000` trong trình duyệt.

---

## 7. Hướng dẫn sử dụng phần mềm

### 7.1. Nhập thông tin học sinh

Tại mục **Thông tin học sinh**:

1. Chọn tuổi: `15`, `16` hoặc `17`.
2. Chọn khối/lớp: `10`, `11` hoặc `12`.
3. Chọn giới tính: Nam/Nữ.
4. Chọn vùng cư trú:
   - `Mountainous`: miền núi
   - `Rural`: nông thôn
   - `Urban`: thành thị
5. Nhập điểm hiện tại của 7 môn trong thang điểm `0–10`.

### 7.2. Nhập thông tin gia đình

Tại mục **Thông tin gia đình**:

1. Nhập tuổi bố trong khoảng `18–100`.
2. Chọn nghề nghiệp bố.
3. Nhập tuổi mẹ trong khoảng `18–100`.
4. Chọn nghề nghiệp mẹ.

Các giá trị nghề nghiệp trong giao diện là:

- `Kinh_Doanh_Nho`
- `Lao_Động_Phổ_Thông`
- `Nông_Lâm_Ngư_Nghiệp`
- `Khác`

### 7.3. Xem kết quả dự báo

1. Nhấn nút **Dự đoán cuối kỳ**.
2. Giao diện hiển thị điểm dự đoán của 7 môn.
3. Mỗi kết quả được làm tròn hai chữ số thập phân.

Điểm trả về luôn nằm trong khoảng `0–10`.

### 7.4. Đối chiếu điểm thực tế

Sau khi có kết quả dự báo:

1. Kéo xuống mục **Độ chính xác dự đoán**.
2. Nhập điểm thực tế của từng môn.
3. Nhấn **Xem biểu đồ sai số**.

Phần mềm sẽ hiển thị:

- Dự đoán cao hơn thực tế: dấu `+`.
- Dự đoán thấp hơn thực tế: dấu `-`.
- Sai số tuyệt đối trung bình (MAE).
- Độ chính xác trung bình.

Công thức hiển thị độ chính xác ước tính cho mỗi môn:

```text
Độ chính xác = (1 - |Điểm dự báo - Điểm thực tế| / 10) × 100%
```

Công thức MAE:

```text
MAE = Trung bình(|Điểm dự báo - Điểm thực tế|) của 7 môn
```

---

## 8. API dự đoán

### Endpoint

```http
POST /api/predict
Content-Type: application/json
```

### Ví dụ dữ liệu gửi

```json
{
  "age": 16,
  "grade": 10,
  "gender": "Nam",
  "area": "Urban",
  "father_age": 45,
  "father_job": "Kinh_Doanh_Nho",
  "mother_age": 42,
  "mother_job": "Khác",
  "scores": {
    "PHYSICS": 7.5,
    "CHEMISTRY": 7.8,
    "BIOLOGY": 8.0,
    "LITERATURE": 7.2,
    "HISTORY": 7.6,
    "ENGLISH": 8.1,
    "MATH": 7.9
  }
}
```

### Ví dụ dữ liệu trả về

```json
{
  "predictions": {
    "MATH": 7.85,
    "LITERATURE": 7.42,
    "PHYSICS": 7.68,
    "CHEMISTRY": 7.91,
    "BIOLOGY": 8.02,
    "HISTORY": 7.55,
    "ENGLISH": 8.12
  }
}
```

---

## 9. Chạy notebook phân tích

Trong VS Code hoặc Jupyter:

1. Chọn kernel Python trong `.venv`.
2. Mở `VNStudentPerformance_281126.ipynb`.
3. Chạy lần lượt các ô trong notebook.

Notebook chứa các bước phân tích dữ liệu, trực quan hóa, huấn luyện mô hình và đánh giá bằng MAE, RMSE, R².

Lưu ý: `create_scaler.py` là tiện ích hỗ trợ tạo scaler và có thể cần điều chỉnh đường dẫn dữ liệu cho phù hợp với vị trí thực tế của tập Excel trước khi chạy lại.

---

## 10. Xử lý lỗi thường gặp

### Lỗi `ModuleNotFoundError`

Đảm bảo đã kích hoạt `.venv` rồi cài lại thư viện:

```powershell
python -m pip install -r requirements.txt
```

### Lỗi thiếu mô hình hoặc scaler

Kiểm tra các tệp trong thư mục `model/` và `scaler/` không bị thiếu hoặc đổi tên. Tên tệp phải khớp với cấu hình trong `app.py`.

### Lỗi không truy cập được trang web

- Kiểm tra máy chủ đang chạy trong Terminal.
- Mở đúng địa chỉ `http://127.0.0.1:5000`.
- Đóng ứng dụng đang chiếm cổng `5000` rồi khởi động lại.

### Lỗi không tương thích scikit-learn

Cài đúng phiên bản:

```powershell
python -m pip install scikit-learn==1.6.1
```

---

## 11. Phạm vi sử dụng

Đồ án được dùng để:

- Minh họa quy trình tiền xử lý dữ liệu và huấn luyện mô hình hồi quy.
- Mô phỏng hệ thống dự báo kết quả học tập.
- Hỗ trợ giáo viên và học sinh theo dõi xu hướng điểm số.
- Đánh giá sai số dự báo giữa kết quả mô hình và kết quả thực tế.

Kết quả dự báo không nên được xem là kết luận tuyệt đối về năng lực hoặc kết quả học tập của học sinh.
