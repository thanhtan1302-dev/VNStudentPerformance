# Dự đoán điểm Toán

Ứng dụng dùng Random Forest được huấn luyện từ `VN Student Performance.xlsx`.

## Chạy lần đầu

1. Mở `VNStudentPerformance_Toan.ipynb` trong VS Code và chọn kernel `.venv`.
2. Cài thư viện: `pip install -r requirements.txt`.
3. Chạy toàn bộ các cell theo thứ tự. Notebook sẽ lưu các mô hình và metadata preprocessing cạnh notebook.
4. Khởi động ứng dụng: `streamlit run app.py`.
5. Mở địa chỉ được Streamlit in ra, thường là `http://localhost:8501`.

Ứng dụng sử dụng `random_forest_model.pkl` và `random_forest_preprocessing.pkl`. Nếu huấn luyện lại notebook, hãy chạy lại toàn bộ cell trước khi mở ứng dụng.