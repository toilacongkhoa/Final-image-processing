# Ứng dụng nhận dạng tiền tệ Việt Nam qua ảnh

Ứng dụng nhận ảnh tờ tiền Việt Nam từ camera hoặc tệp tải lên, rồi dự đoán và hiển thị mệnh giá. Đây là [đề tài số 11 của đồ án cuối kỳ môn Xử lý ảnh số](docs/DoAn.pdf#page=3).

## Bộ dữ liệu

Bộ dữ liệu tham khảo gồm 2.987 ảnh có nhãn cho 9 mệnh giá từ 1.000 đến 500.000 đồng, theo giấy phép CC BY 4.0. [Vietnamese Currency Dataset trên Roboflow](https://universe.roboflow.com/first-qkz37/vietnamese-currency-lgi9i/dataset/5)

## Môi trường Python

Mở PowerShell tại thư mục gốc của repo, rồi chạy lần lượt.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Khi dùng xong, chạy `deactivate` để thoát môi trường ảo. Nếu muốn xóa hẳn môi trường, xóa thư mục `.venv` sau khi thoát.

yêu cầu ảnh trainning có kích thước 256×128 px (rộng × cao)
Đưa vào HOG ở 128×64 px
sửa lại K sau khi có tập train