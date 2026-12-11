svm là thuận toán học máy có giám sát, dùng để phân loại
ý tưởng: mỗi dữ liệu là một con số, tìm một đường thẳng / mặt phẳng chia nhóm dữ liệu sao cho khoảng cách giữa giữa chúng an toàn(lớn) -> tối đa hóa Margin

Hyperplane: siêu phẳng dùng để phân chia các nhóm dữ liệu
Margin: Khoảng cách giữa hai biên
Support Vector: các điểm dữ liệu gần siêu phẳng nhất, quyết định vị trí của đường phân chia

C: mức độ phạt khi dữ liệu vi phạm biên phân lớp
Gamma: phạm vi ảnh hưởng của từng điểm dữ liệu đối với Kernel RBF
Degree: bậc của Polynomial Kernel
Kernel: loại hàm Kernel được sử dụng

C nhỏ thì margin rộng(chấp nhận nhiều phạm vi) và C lớn thì margin nhỏ(giảm lỗi khi huyến luyện)

Hard Margin và Soft Margin
Hard Margin: Không cho phép bất kỳ dữ liệu nào bị phân loại sai hoặc nằm bên trong Margin
Soft Margin (phổ biến): Cho phép vi phạm Margin hoặc bị phân loại sai để duy trì khả năng phân loại tốt cho phần lớn dữ liệu.

SVM cơ bản là thuật toán phân loại nhị phân (Binary Classification). Để phân loại nhiều giá trị (Multiclass Classification) ta dùng OvR hoặc OvO
OvR: đặt tất cả dữ liệu vào mô hình, mỗi mô hình sẽ coi một mệnh giá là lớp +1, tất cả mệnh giá còn lại là lớp -1: -> có bao nhiêu loại dữ liệu cần chia có bấy nhiêu mô hình svm
mỗi mô hình có hàm quyết địng riêng: đưa vectoc đặt trưng vào các mô hình -> mô hình nào có giá trị hàm quyết định lớn nhất thì chọn mô hình đó là đáp án
OvO: mỗi mô hình chỉ được huấn luyện bằng hai dữ liệu, bỏ qua tất cả các giữ liệu khác. -> Số mô hình cần huấn luyện ={K(K-1)} / 2
đưa vector đặ trưng vào hàm quyết định của từng mô hình: mô hình có giá trị quyết định âm / dương thì bỏ phiếu cho dữ liệu tương ứng, khi kết thúc chọn dữ liệu có số quyết cao nhất








sửa lại C




Linear SVM – SVM tuyến tính
Non-linear SVM – SVM phi tuyến