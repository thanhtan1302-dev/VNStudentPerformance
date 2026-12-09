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

Gói miễn phí có thể đưa dịch vụ vào trạng thái ngủ khi không được sử dụng; lần truy cập đầu tiên sau đó có thể mất thêm thời gian. Hệ thống tệp của dịch vụ miễn phí là tạm thời, nên lịch sử dự đoán và các mô hình được huấn luyện khi đang chạy sẽ không được bảo đảm tồn tại sau khi dịch vụ khởi động lại hoặc deploy lại.
