trích xuất HSV

1. chuyển ảnh từ GRB sang HSV
V (độ sáng): giá trị lớn nhất trong ba kênh R, G, B.
S (độ bão hòa): chênh lệch giữa kênh lớn nhất và nhỏ nhất.
H (sắc màu): dựa vào kênh nào lớn nhất và hai kênh còn lại chênh nhau bao nhiêu, từ đó xác định vị trí trên vòng màu.
max = max(R, G, B), min = min(R, G, B), Δ = max − min
Nếu Δ = 0 (màu xám): H = 0 theo quy ước.
Nếu max = R: H = 60° × ((G − B) / Δ mod 6)
Nếu max = G: H = 60° × ((B − R) / Δ + 2)
Nếu max = B: H = 60° × ((R − G) / Δ + 4)
H thuộc [0°, 360°)

2. chia các pixel vào các khoảng được định nghĩa trước để xem chúng chiếm bao nhiêu phần của anh
H — 18 khoảng, mỗi khoảng 10 đơn vị: 0–9, ..., 170–179
S — 4 khoảng, mỗi khoảng 64 đơn vị: 0–63, ..., 192–255
V — 4 khoảng, mỗi khoảng 64 đơn vị: 0–63, ..., 192–255
18x4x4 tạo ra 288 ô histogram.

3. đếm xem mỗi nhóm HSV có bao nhiêu pixel

4. chia các ô histogram chi tổng pixel (chuẩn hóa L1), sau đó xếp 288 giá trị đã tính là một vector duy nhất
Vị trí của ô [H, S, V] trong vector được tính bằng H * 16 + S * 4 + V