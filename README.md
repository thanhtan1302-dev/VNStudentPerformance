# Dự đoán điểm Toán

Ứng dụng dùng Random Forest được huấn luyện từ `VN Student Performance.xlsx`.

## Chạy lần đầu

1. Mở `VNStudentPerformance_Toan.ipynb` trong VS Code và chọn kernel `.venv`.
2. Cài thư viện: `pip install -r requirements.txt`.
3. Chạy toàn bộ các cell theo thứ tự. Notebook sẽ lưu các mô hình và metadata preprocessing cạnh notebook.
4. Khởi động ứng dụng: `streamlit run app.py`.
5. Mở địa chỉ được Streamlit in ra, thường là `http://localhost:8501`.

Ứng dụng sử dụng `random_forest_model.pkl` và `random_forest_preprocessing.pkl`. Nếu huấn luyện lại notebook, hãy chạy lại toàn bộ cell trước khi mở ứng dụng.

## Triển khai lên Render

Repo có `render.yaml` để Render cài dependencies và khởi động Streamlit tự động.

1. Đẩy thay đổi lên nhánh mặc định của GitHub.
2. Trên [Render](https://render.com/), chọn **New + → Blueprint** và kết nối repo này.
3. Chọn nhánh mặc định; Render sẽ đọc `render.yaml`. Xác nhận tạo dịch vụ web miễn phí và chờ deploy hoàn tất.
4. Mở URL `.onrender.com` mà Render cung cấp.

Gói miễn phí có thể đưa dịch vụ vào trạng thái ngủ khi không được sử dụng; lần truy cập đầu tiên sau đó có thể mất thêm thời gian. Hệ thống tệp của dịch vụ miễn phí là tạm thời, vì vậy không nên dùng file CSV cục bộ làm nơi lưu lịch sử lâu dài.

### Lưu lịch sử dự đoán ổn định bằng PostgreSQL

Ứng dụng hỗ trợ PostgreSQL qua biến môi trường `DATABASE_URL`. Có thể dùng Supabase hoặc một dịch vụ PostgreSQL tương thích:

1. Tạo một project PostgreSQL, rồi sao chép connection string có SSL (ví dụ URI dạng `postgresql://...` với `sslmode=require`). Không đưa URI này vào GitHub.
2. Trong Render, mở dịch vụ `vnstudentperformance` → **Environment** → thêm biến `DATABASE_URL` với URI vừa sao chép. Lưu thay đổi để Render deploy lại.
3. Ứng dụng tự tạo bảng `public.prediction_history` khi khởi động. Lần đầu kết nối, dữ liệu hiện có trong `prediction_history.csv` được nhập vào bảng; những lần dự đoán, sửa hoặc xóa sau đó được lưu vào PostgreSQL.
4. CSV trong dịch vụ chỉ còn là bản đồng bộ tạm để giữ tương thích với chức năng huấn luyện; cơ sở dữ liệu là nơi lưu lịch sử chính.

Không chia sẻ `DATABASE_URL` hoặc đưa nó vào commit. Dữ liệu học sinh có thể nhạy cảm; chỉ lưu dữ liệu bạn có quyền sử dụng và giới hạn quyền truy cập cơ sở dữ liệu.
