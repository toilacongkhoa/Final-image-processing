# Ứng dụng nhận dạng tiền tệ Việt Nam qua ảnh

## 4. Phương pháp đề xuất / mô hình

- Xây dựng ít nhất một pipeline hoàn chỉnh và triển khai ít nhất một thuật toán hoặc mô hình chính để nhận dạng mệnh giá.
- Giải thích vì sao chọn thuật toán hoặc mô hình đó.
- Mô tả rõ đầu vào là ảnh tờ tiền và đầu ra là mệnh giá dự đoán.
- Vẽ sơ đồ pipeline xử lý ảnh và minh họa các bước xử lý.
- Trình bày mã giả hoặc mô tả thuật toán.

Nếu dùng Deep Learning, trình bày cách chia tập train, validation và test, biểu đồ loss và accuracy, cùng các thông số epoch, batch size, optimizer và learning rate.

## 5. Thí nghiệm – kết quả – so sánh

- Dùng **Accuracy, Precision, Recall, F1-score** để đánh giá bài toán phân loại.
- **Bảng so sánh kết quả** giữa các mô hình và giữa các kỹ thuật tiền xử lý.
- **Hình minh họa kết quả** gồm ảnh gốc đầu vào, ảnh sau xử lý và ảnh thể hiện dự đoán của mô hình.
- **Phân tích kết quả** giải thích vì sao mô hình cho kết quả tốt hoặc kém, các lỗi thường gặp, điều kiện hạn chế của bộ dữ liệu và hướng cải thiện.

[Yêu cầu đồ án môn Xử lý ảnh số, mục 2, 3 và 5](../docs/YeuCauDoAn.pdf)

SVM và KNN.
yêu cầu ảnh trainning có kích thước 256×128 px (rộng × cao)
Đưa vào HOG ở 128×64 px
sửa lại K sau khi có tập train