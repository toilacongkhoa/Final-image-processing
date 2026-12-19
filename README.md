# Nhận dạng mệnh giá tiền Việt Nam qua ảnh

Dự án dùng SVM và KNN với đặc trưng HOG, HSV và HOG + HSV. [Đề tài số 11 môn Xử lý ảnh số](docs/DoAn.pdf#page=3)

Ảnh đã xử lý có kích thước 256 × 128 px. [Nguồn dữ liệu Roboflow (CC BY 4.0)](https://universe.roboflow.com/first-qkz37/vietnamese-currency-lgi9i/dataset/5)

## Hướng dẫn chạy

1. [Tải bốn thư mục dữ liệu và mô hình từ Google Drive](https://drive.google.com/drive/folders/1t98Und7a_4GOa0sEfZslLizbBxDM3E21).
2. Đặt `train/`, `val/` và `test/` vào `data/`, rồi đặt `models/` vào `artifacts/`.
3. Mở PowerShell tại thư mục gốc của dự án và chạy các lệnh sau.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

`main.py` đánh giá 6 mô hình đã lưu trên 99 ảnh test và ghi kết quả vào `artifacts/reports/`.


## Chạy giao diện Web Demo (VND Scanner)

Sau khi hoàn thành các bước cài đặt môi trường và tải mô hình vào `artifacts/models/` ở trên, chạy ứng dụng web bằng Streamlit:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

*(Hoặc chạy trực tiếp không cần kích hoạt trước: `.\.venv\Scripts\python.exe -m streamlit run app.py`.)*

Giao diện `app.py` hỗ trợ nạp ảnh, chụp qua Webcam hoặc chọn khung hình từ Video; cho phép chọn 1 trong 6 mô hình (`SVM` / `KNN`), xem 5 bước xử lý trung gian, và có tùy chọn bỏ qua tiền xử lý khi thử nghiệm trực tiếp ảnh chuẩn `256 × 128` trong `data/test/`.
