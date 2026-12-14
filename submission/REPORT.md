# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603388
- **Họ và tên:** Nguyễn Thùy Dương
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| #   | Câu hỏi                                                                                                                                                                                                                  | Dự đoán                                                                                                                                                                                                              |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao?                                                          | Em dự đoán Recall đêm mưa đo được sẽ tăng vì các khung hình gần giống nhau trong cùng một cảnh có thể xuất hiện ở cả tập huấn luyện và tập kiểm định. Sự rò rỉ này khiến điểm cao hơn khả năng nhận diện ở cảnh mới. |
| 2   | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày?                                                                             | Em dự đoán Recall đêm mưa có thể tăng nhẹ vì mô hình được xem thêm nhiều cảnh đêm mưa. Tuy nhiên, nhãn sai có thể khiến mô hình học nhầm đặc trưng và làm giảm Recall ban ngày.                                      |
| 3   | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không?                                                                                                 | Em dự đoán 360 lượt mẫu vẫn chỉ cung cấp thông tin từ 24 khung hình gốc. Việc lặp lại không tạo thêm tình huống mới và có thể khiến mô hình học thuộc các mẫu cũ.                                                    |
| 4   | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Em dự đoán cách thêm nhiễu khớp với thống kê của log đêm mưa thật sẽ tốt hơn vì mô phỏng sát hơn tình trạng mất tín hiệu ngoài thực tế. Nhiễu quá mạnh có thể làm mất các đặc trưng cần cho nhận diện.               |
| 5   | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật?                                                           | Em sẽ so sánh Recall của nhóm `day_clear` ở mức α = 85% với Recall của v1 trên cùng tập kiểm định thật. Em dự đoán Recall ban ngày sẽ giảm dù Recall đêm mưa có thể tăng. Đây là dấu hiệu mô hình đang quên nhóm cũ. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

| Cách chia | Recall ban ngày quang | Recall đêm mưa | Macro Recall | Khung kiểm định rò rỉ |
|---|---:|---:|---:|---:|
| Theo cảnh | 96,67% | 66,67% | 89,17% | 0/612 |
| Theo khung | 95,14% | 95,45% | 95,38% | 432/432 |

Khi chia theo cảnh, Recall tổng đạt 90,85% dù mô hình bỏ sót khoảng một phần ba số ca dương tính đêm mưa. Nhóm ban ngày quang có 360 khung, gấp ba lần nhóm đêm mưa. Recall tổng gộp các ca dương tính nên nhóm đông có thể che khuất lỗi ở nhóm hiếm.

Khi chia theo khung, 216 cảnh xuất hiện ở cả hai tập. Mô hình có thể nhận ra bối cảnh từ những khung liền kề đã gặp lúc huấn luyện. Recall đêm mưa tăng **28,79 điểm phần trăm** (`optimism_gap = 0,287879`). Hai tập kiểm định cũng khác kích thước, nên mức chênh này không chứng minh mô hình nhận diện tốt hơn ở cảnh mới.

![Recall theo từng điều kiện](../results/fig_cp1_slices.png)

## 3. Làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Bước | Bị loại | Còn lại |
|---|---:|---:|
| Dữ liệu ban đầu | — | 640 |
| Thiếu vật | 59 | 581 |
| Lệch hộp | 59 | 522 |
| Vật thừa chưa gán nhãn | 61 | 461 |
| Gần trùng với tập kiểm định | 23 | 438 |
| Gần trùng trong tập sinh | 84 | 354 |

Bộ lọc nhãn giữ 72,03% số mẫu. Trong tập kiểm tay, cả 35 mẫu được giữ đều sạch, tương ứng Precision 100%. Bộ lọc loại được 100% mẫu lỗi đã kiểm tay. Kết quả này chưa bảo đảm toàn bộ 354 mẫu đều sạch. CP3 chọn tiếp 140 mẫu theo độ bất định và hạn mức mỗi lớp. CP5 dùng cả 354 mẫu sau khử trùng.

Tập huấn luyện chia theo cảnh có 504 + 96 + 72 = 672 khung thuộc ba nhóm còn lại và 12 khung đêm mưa. Khi tăng trọng số nhóm đêm mưa lên 15 lần, toàn tập có 672 + 12 × 15 = 852 lượt. Theo công thức Kish, ESS = 852² / (672 + 12 × 15²) ≈ **215,27**, chỉ bằng 25,27% mức 852 của tập cùng kích thước có trọng số đều. Việc lặp lại dồn trọng số vào ít khung, khiến tổng bình phương trọng số tăng nhanh.

![Số mẫu sau từng bước lọc](../results/fig_cp3_funnel.png)

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

Trong 420 mẫu mô phỏng, 9 mẫu chứa NaN hoặc Inf và 4 mẫu có giá trị vượt ngưỡng. Sau khi loại chúng, còn 407 mẫu. Log thật có tỷ lệ rớt tín hiệu `dropout_p = 0,174107` và khoảng cách L2 giữa hai vector trung bình `mean_l2_gap = 8,167515`.

| Cấu hình | Recall đêm mưa | Recall ban ngày quang |
|---|---:|---:|
| Chỉ dữ liệu thật | 66,67% | 96,67% |
| Mô phỏng gốc | 68,33% | 60,00% |
| Nhiễu rộng | 86,67% | 96,67% |
| Nhiễu theo log thật | **96,67%** | 96,11% |

Mô phỏng gốc lệch thang đo và thiếu hiện tượng rớt tín hiệu. Khi trộn trực tiếp, Recall ban ngày giảm 36,67 điểm phần trăm. Nhiễu rộng giúp cải thiện nhưng mức rớt 78% cao hơn nhiều so với 17,41% đo được, có thể xóa mất tín hiệu hữu ích. Targeted DR căn chỉnh từng kênh theo các giá trị còn tín hiệu rồi mới mô phỏng dropout. So với nhiễu rộng, Recall đêm mưa tăng 10 điểm phần trăm, còn Recall ban ngày giảm 0,56 điểm.

![So sánh các cách xử lý mô phỏng](../results/fig_cp4_sim_dr.png)

## 5. Chọn tỷ lệ trộn và bàn giao det-v2 (CP5)

**Chọn α = 0,30.** Ở cùng tổng trọng số huấn luyện và ngưỡng 0,50, kết quả trên tập kiểm định thật như sau.

| Phương án | Recall đêm mưa | F1 ban ngày quang |
|---|---:|---:|
| v1, α = 0 | 66,67% | 96,67% |
| Trộn chưa lọc, α = 0,30 | 60,00% | 77,51% |
| Đã lọc và Targeted DR, α = 0,30 | 98,33% | 94,34% |

Mức giảm tối đa 4 điểm phần trăm đặt sàn F1 và Recall ban ngày ở 92,67%. Với α = 0,65, F1 chỉ đạt 92,18%. Với α = 0,85, cả F1 (89,01%) và Recall (92,22%) đều dưới sàn. Trong các tỷ lệ hợp lệ, α = 0,30 và 0,45 cùng đạt Recall đêm mưa 98,33%. Mức 0,30 dùng ít dữ liệu tổng hợp hơn theo trọng số và giữ F1 ban ngày cao hơn (94,34% so với 93,80%).

![Hiệu năng theo tỷ lệ trộn](../results/fig_cp5_mixing.png)

Đường chấm `corrupted_synth_test_recall` đạt 98,74% ở cả hai tỷ lệ bị loại. Tập kiểm tra có lẫn ảnh sinh có thể ưu tiên mô hình quen đặc trưng của bộ sinh và không phản ánh mức giảm F1 ban ngày. Chỉ tối ưu đường này sẽ bỏ qua cả hai vi phạm trên.

**Ngưỡng bàn giao là 0,65.** Sau hiệu chuẩn, FPR ban ngày là 4,44%, dưới giới hạn 5%. F1 đêm mưa đạt 97,44%, Recall đêm mưa đạt 95,00%. F1 và Recall ban ngày lần lượt là 94,68% và 93,89%. ECE của xác suất dự đoán là 0,042157. Việc đổi ngưỡng thay đổi quyết định phân loại nhưng giữ nguyên xác suất dùng để tính ECE.

### Bốn lỗi cài sẵn

| Lỗi | Vị trí | Hậu quả và cách sửa |
|---|---|---|
| B1 | `audit.optimism_gap` | Phép trừ ngược dấu khiến điểm bị thổi phồng trông như giảm. Lấy Recall chia theo khung trừ Recall chia theo cảnh. |
| B2 | `label_trust.box_area` | Hộp đảo cả hai trục vẫn có thể cho diện tích dương. Chặn từng kích thước ở 0 trước khi nhân. |
| B3 | `sim_adapt.channel_mean_std` | Thống kê chung làm mất khác biệt thang đo giữa các kênh. Tính theo cột và chặn độ lệch chuẩn ở 10⁻⁶. |
| B4 | `mixing.expected_calibration_error` | Trung bình đều cho khoảng ít mẫu ảnh hưởng quá lớn. Nhân sai số từng khoảng với tỷ lệ mẫu trong khoảng đó. |

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

1. **Đúng về chiều tăng.** Recall đêm mưa tăng từ 66,67% lên 95,45% khi chia theo khung. Mọi khung kiểm định đều thuộc cảnh đã có trong tập huấn luyện.
2. **Lệch ở đêm mưa.** Trộn thô làm Recall đêm mưa giảm xuống 60,00%. F1 ban ngày giảm xuống 77,51%, phù hợp với lo ngại suy giảm hiệu năng. Thí nghiệm trộn cả dữ liệu sinh và mô phỏng gốc, nên chưa tách riêng tác động của nhãn sai. JSON chỉ báo F1 ban ngày cho cấu hình này, chưa đủ để kết luận về Recall ban ngày.
3. **Đúng về nguyên lý.** Câu hỏi giả định 24 khung, còn dữ liệu cá nhân có 12 khung đêm mưa trong tập huấn luyện. Lặp 12 khung thành 180 lượt không tạo thêm cảnh mới. ESS của toàn tập chỉ đạt 215,27 trên 852 lượt.
4. **Đúng.** Nhiễu theo log thật đạt Recall đêm mưa 96,67% so với 86,67% của nhiễu rộng. Mức dropout sát thực tế giúp giữ lại nhiều tín hiệu hơn.
5. **Đúng về dấu hiệu suy giảm.** Ở α = 0,85, Recall ban ngày giảm từ 96,67% xuống 92,22% trong khi Recall đêm mưa đạt 100%. F1 ban ngày đã vi phạm giới hạn ngay từ α = 0,65 nên cần theo dõi cả hai chỉ số.

**Đề xuất cho Day 28.** Cố định cấu hình trong [candidate_v2.json](../results/candidate_v2.json). Phát lại cùng các cảnh mới cho v1 và v2, tách theo cảnh và điều kiện thời tiết. Kiểm tra các lần bỏ sót người đi bộ, xe đạp trong mưa và các lần phanh nhầm ban ngày. Sau đó chạy mô phỏng vòng kín để đo va chạm, suýt va chạm và phanh nhầm trên cùng quãng đường. Tạm hoãn phát hành nếu FPR ban ngày vượt 5%, F1 hoặc Recall ban ngày giảm quá 4 điểm phần trăm, hoặc số sự cố an toàn tăng so với v1.
