KNN (K-Nearest Neighbors) là thuật toán phân loại bằng cách tìm K mẫu đã gắn nhãn gần nhất, rồi chọn nhãn xuất hiện nhiều nhất trong số đó.

mỗi ảnh được chuyển thành một vector đặc trưng HOG, HSV hoặc HOG+HSV.
Khi gặp ảnh mới, KNN so sánh vector của ảnh đó với các vector trong tập huấn luyện.
Ví dụ, nếu K = 3 và ba mẫu gần nhất có nhãn 10.000đ, 10.000đ, 20.000đ, KNN dự đoán 10.000đ.

K là số mẫu tham gia bỏ phiếu. “Gần” ở đây là gần về vector đặc trưng.