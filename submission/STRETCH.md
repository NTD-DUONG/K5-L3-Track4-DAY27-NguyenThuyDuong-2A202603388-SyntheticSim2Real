# Phần mở rộng · Lab Day 27

Nguyễn Thùy Dương · 2A202603388 · L3

Hai thí nghiệm dùng cùng cách chia theo cảnh với CP5, 684 đơn vị trọng số huấn luyện, 407 mẫu mô phỏng đã hiệu chỉnh với seed 12 và cùng tập kiểm định thật. Khi chọn α, ngưỡng phân loại là 0,50. Cả F1 và Recall ban ngày phải đạt ít nhất 92,67% (giảm tối đa 4 điểm phần trăm so với v1).

## ST1 · Hiệu chỉnh bộ lọc nhãn

[Mã quét ngưỡng](../stretch/tune_trust.py) thử 10.201 cặp IoU và điểm tin cậy từ 0 đến 1, bước 0,01. Bộ lọc loại hộp rỗng và mẫu có vật ma. Trong các cặp có Precision ít nhất 98% trên 60 mẫu kiểm tay, ưu tiên giữ nhiều mẫu kiểm tay nhất, sau đó giữ nhiều mẫu nhất trên toàn kho. Nếu vẫn hòa, chọn cặp gần ngưỡng gốc nhất theo tổng khoảng cách tuyệt đối. Quá trình chọn ngưỡng lọc không dùng Recall kiểm định.

| Chỉ số | Gốc | Sau quét |
|---|---:|---:|
| IoU tối thiểu | 0,60 | 0,01 |
| Điểm tin cậy tối thiểu | 0,55 | 0,55 |
| Mẫu sạch trong số mẫu kiểm tay được giữ | 35/35 | 35/35 |
| Precision trên mẫu được giữ | 100% | 100% |
| Sau lọc nhãn | 461 | 466 |
| Sau loại rò rỉ và trùng lặp | 354 | 359 |
| Recall đêm mưa tại cùng α = 0,30 | 98,33% | 96,67% |
| α được chọn lại theo CP5 | 0,30 | 0,65 |
| Recall đêm mưa tại α được chọn | 98,33% | 100,00% |
| Ngưỡng quyết định sau hiệu chuẩn | 0,65 | 0,70 |
| Recall đêm mưa sau hiệu chuẩn | 95,00% | 96,67% |
| FPR ban ngày sau hiệu chuẩn | 4,44% | 4,44% |

**Giữ thêm 5 mẫu chưa đủ để kết luận bộ lọc tốt hơn.** Khi cố định α = 0,30, Recall đêm mưa giảm 1,67 điểm phần trăm (tính trước làm tròn). Sau khi chọn lại α và hiệu chuẩn, Recall tăng 1,67 điểm so với cấu hình bàn giao gốc. Ở α = 0,65 trước hiệu chuẩn, F1 ban ngày chỉ đạt 92,97%, sát mức sàn, còn Recall ban ngày đạt 95,56%.

Ngưỡng IoU 0,01 chấp nhận cả hộp gần như không giao nhau. Cả hai bộ lọc giữ đủ 35 mẫu sạch trong tập kiểm tay nên chính các mẫu ngoài tập này quyết định kết quả phá hòa. Precision trên tập dùng để chọn ngưỡng có thể quá lạc quan. Nên kiểm tay thêm 5 mẫu mới và đánh giá trên cảnh độc lập trước khi thay cấu hình gốc.

## ST2 · Chọn một nửa số mẫu theo độ bất định

[Mã thí nghiệm](../stretch/hard_mining.py) dùng bộ lọc gốc để tách ảnh hưởng của ST2 khỏi ST1. Kho gồm 354 mẫu AI sinh đã lọc và 407 mẫu mô phỏng đã hiệu chỉnh. Cả hai cách lấy 380 trong 761 mẫu, làm tròn xuống. Mô hình v1 chỉ học từ dữ liệu thật. Cách chọn mẫu khó lấy 380 giá trị |p − 0,5| nhỏ nhất, gồm 208 mẫu dương. Cách ngẫu nhiên lấy không hoàn lại với 20 seed từ 0 đến 19. Mỗi lần giữ nguyên tập con khi quét α.

![So sánh Recall đêm mưa, F1 và Recall ban ngày theo tỷ lệ trộn](../stretch/hard_mining.png)

Vùng xanh biểu thị trung bình ± một độ lệch chuẩn giữa 20 lần chọn ngẫu nhiên. Đường ngang chấm biểu thị mức sàn ban ngày. Các số trong bảng tính theo %.

| α | Recall đêm mưa, mẫu khó | Recall đêm mưa, ngẫu nhiên | F1 ngày, mẫu khó | F1 ngày, ngẫu nhiên | Recall ngày, mẫu khó | Recall ngày, ngẫu nhiên |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 66,67 | 66,67 | 96,67 | 96,67 | 96,67 | 96,67 |
| 0,10 | 90,00 | 90,58 | 95,91 | 95,92 | 97,78 | 97,67 |
| 0,20 | 96,67 | 96,25 | 95,65 | 95,35 | 97,78 | 97,69 |
| 0,30 | 96,67 | 97,75 | 94,59 | 94,31 | 97,22 | 97,06 |
| 0,45 | 98,33 | 98,92 | 94,09 | 93,48 | 97,22 | 96,36 |
| 0,65 | 98,33 | 100,00 | 93,30 | 92,16 | 96,67 | 95,06 |
| 0,85 | 100,00 | 100,00 | 91,40 | 88,69 | 94,44 | 92,11 |

**Với mẫu khó, chọn α = 0,45.** Recall đêm mưa bằng mức tại α = 0,65 và F1 ban ngày cao hơn. Tại α = 0,45, chọn ngẫu nhiên có Recall đêm mưa trung bình cao hơn khoảng 0,59 điểm, còn mẫu khó giữ F1 ban ngày cao hơn khoảng 0,61 điểm. Ở α = 0,65, chỉ đường trung bình ngẫu nhiên vi phạm sàn F1. Khi chọn riêng từng seed, 8 lần chọn α = 0,30, 9 lần chọn 0,45 và 3 lần chọn 0,65.

Với 380 mẫu khó, Recall đêm mưa đạt cùng mức 98,33% như CP5 dùng cả kho ở ngưỡng 0,50, nhưng cần tăng α từ 0,30 lên 0,45. Kết quả cho thấy có thể giảm số mẫu tổng hợp đưa vào huấn luyện. Tổng trọng số vẫn giữ nguyên và v1 vẫn phải chấm điểm cả kho, nên không thể suy ra thời gian chạy giảm một nửa.

## Chạy lại từ thư mục gốc

Sau khi sinh dữ liệu theo MSHV và kích hoạt môi trường, chạy hai lệnh sau. [Mã dùng chung](../stretch/common.py) kiểm tra tổng trọng số ở mỗi tỷ lệ. Lệnh thứ hai tạo lại biểu đồ trong thư mục stretch.

```powershell
python -m stretch.tune_trust
python -m stretch.hard_mining
```
