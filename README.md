# Ứng dụng nhận dạng tiền tệ Việt Nam qua ảnh

Ứng dụng nhận ảnh tờ tiền Việt Nam từ camera hoặc tệp tải lên, rồi dự đoán và hiển thị mệnh giá. Đây là [đề tài số 11 của đồ án cuối kỳ môn Xử lý ảnh số](docs/DoAn.pdf#page=3).

## Bộ dữ liệu

Bộ dữ liệu tham khảo gồm 2.987 ảnh có nhãn cho 9 mệnh giá từ 1.000 đến 500.000 đồng, theo giấy phép CC BY 4.0. [Vietnamese Currency Dataset trên Roboflow](https://universe.roboflow.com/first-qkz37/vietnamese-currency-lgi9i/dataset/5)

Bản dataset đã xử lý dùng cho dự án nằm tại `data/`. Ảnh có kích thước 256 × 128 px. Mỗi tập có `labels.csv` với hai cột `filename` và `denomination_vnd`.

| Tập | Số ảnh | Mục đích |
| --- | ---: | --- |
| `train` | 1.365 | Huấn luyện SVM và KNN |
| `val` | 98 | Dữ liệu validation |
| `test` | 99 | Đánh giá cả sáu cấu hình |

## Cấu trúc dự án

```text
banknotes.py       Điểm vào cho lệnh python -m banknotes
src/
  banknotes/
    __main__.py    Lệnh chạy pipeline
    extract.py     Trích xuất HOG, HSV và HOG + HSV
    train.py       Huấn luyện SVM tuyến tính và KNN
    predict.py     Dự đoán mệnh giá từ ảnh
    evaluate.py    Đánh giá và xuất báo cáo
data/
  train/
  val/
  test/
artifacts/
  models/          Model OpenCV dạng XML
  reports/         Báo cáo từng model và bảng so sánh CSV
docs/              Tài liệu môn học
khoa/              Mã và dữ liệu mẫu gốc
```

## Môi trường Python

Mở PowerShell tại thư mục gốc của repo, rồi chạy lần lượt.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Chạy dự án

Huấn luyện và đánh giá cả sáu cấu hình SVM/KNN với HOG, HSV và HOG + HSV.

```powershell
python -m banknotes run
```

Có thể chạy từng bước hoặc dự đoán một ảnh.

```powershell
python -m banknotes train --model svm_hog_hsv
python -m banknotes evaluate --model svm_hog_hsv
python -m banknotes predict data/test/001000_10.jpg --model svm_hog_hsv
```

HOG dùng ảnh xám 128 × 64 px. HSV dùng histogram màu 288 phần tử. Cấu hình kết hợp chuẩn hóa L2 từng vector trước khi nối. KNN dùng K = 1 theo mã mẫu.

`artifacts/reports/` chứa báo cáo TXT cho từng mô hình với accuracy, macro precision, macro recall, macro F1 và điểm theo từng mệnh giá trên tập test. Các lệnh tạo thư mục `artifacts/` khi chạy.
