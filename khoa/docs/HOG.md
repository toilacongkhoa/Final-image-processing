trích xuất HOG

Tính gradient tại mỗi pixel bằng sai phân trung tâm (central difference)
[-1, 0, 1] là mặt nạ dùng để tính Gx( = I_phải - I_trái)
[-1,
  0,
  1] là mặt nạ dùng để tính Gy( = I_dưới - I_trên)

1. tính độ lớn mỗi gradient (Magnitude) và hướng của mỗi gradient

2. Chia ảnh thành các ô nhỏ (cell): kích thước các cell tùy người dùng, mỗi cell tính tổng Magnitude theo mỗi hướng.

3. gom các ô kề nhau thành 1 khối (block) thường là 2x2, tính chuẩn L2 cho mỗi hướng (căn tổng các bình phương giá trị tính ở trên) rồi lấy giá trị ở bước 2 chia cho cái đã tính

giả sử: 1 block 4 cell, có 9 hướng
-> Output là 1 vector gồm 36 số thực vì có 4 cell × 9 nhóm hướng.
-> [9 số của cell 1 | 9 số của cell 2 | 9 số của cell 3 | 9 số của cell 4]

4. ghép các vector đã chuẩn hóa của từng block thành một vector HOG duy nhất

giả sử: 1 block có 36 số. Nếu ảnh có 2 block
-> [36 số của block 1 | 36 số của block 2]