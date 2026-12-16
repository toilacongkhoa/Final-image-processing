trích xuất HOG

Tính gradient tại mỗi pixel bằng sai phân trung tâm (central difference)
[-1, 0, 1] là mặt nạ dùng để tính Gx( = I_phải - I_trái)
[-1,
  0,
  1]
là mặt nạ dùng để tính Gy( = I_dưới - I_trên)

1. tính độ lớn mỗi gradient (Magnitude) và hướng của mỗi gradient

2. chia ảnh thành các ô nhỏ (cell): kích thước các cell tùy người dùng (8 x 8), mỗi cell tính tổng Magnitude theo mỗi nhóm hướng ([0°, 180°) thành 9 nhóm, mỗi nhóm rộng 20°).

3. ghép 9 giá trị của mỗi cell trong block (mặc định 2x2 cell) thành vector 36 số. Chuẩn hóa chung vector này bằng L2, Cell dùng chung được chuẩn hóa riêng trong từng block (36 giá trị cho mỗi block)

giả sử: 1 block 4 cell, có 9 hướng
-> Output là 1 vector gồm 36 số thực vì có 4 cell × 9 nhóm hướng.
-> [9 số của cell 1 | 9 số của cell 2 | 9 số của cell 3 | 9 số của cell 4]

4. ghép các vector đã chuẩn hóa của từng block thành một vector HOG duy nhất (các block thường trượt qua nhau theo khoảng cách 1 cell, nên cell dùng chung cho nhiều block)

giả sử: 1 block có 36 số. Nếu ảnh có 2 block
-> [36 số của block 1 | 36 số của block 2]

HOG dùng 128×64 vì đây là kích thước cân bằng giữa độ chi tiết và số chiều. Nó đủ bố cục để phân biệt mệnh giá, chịu được ảnh cắt lệch, và 3.780 chiều vẫn vừa sức SVM/KNN với khoảng 2.000 ảnh train