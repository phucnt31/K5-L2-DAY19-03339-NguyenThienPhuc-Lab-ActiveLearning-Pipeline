# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (cố định trên toàn bộ các vòng `baseline`, `round0`, `round1`, `round2`; cấu hình train cố định 50 epoch, `imgsz=640`, `freeze=23`, `batch=8`, `optimizer=AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp (`car`, `truck`, `pedestrian`):**
  - Tổng cộng **30 ảnh test** thuộc 3 đoạn ghi (`R04`, `R05`, `R06`, mỗi đoạn 10 ảnh), trong đó có 28 ảnh chứa đối tượng và 2 ảnh trống (0 box).
  - Tổng cộng **98 box** hợp lệ: **`car`: 85**, **`truck`: 5**, **`pedestrian`: 8**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:**
  - Dùng lệnh `python3 tools/al.py init --seed 42` để chọn ngẫu nhiên phân tầng theo đoạn ghi trên toàn bộ 7 đoạn ghi của `pool` (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh), đồng thời giữ khoảng cách tối thiểu 3 giây giữa các ảnh cùng đoạn ghi.
  - **Lý do:** Tránh tình trạng nhiều ảnh liên tiếp giống bối cảnh nhau, giúp mô hình vòng 0 được tiếp xúc với nhiều đoạn đường, điều kiện ánh sáng và mật độ giao thông khác nhau ngay từ đầu. Bộ `round0` sau gán gồm 20 ảnh (4 ảnh trống) với 44 box (`car`: 36, `truck`: 5, `pedestrian`: 3).
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Tuân thủ chặt [docs/GUIDELINE.md](docs/GUIDELINE.md) cho cả bộ test và tất cả các vòng train, đồng thời giữ nhất quán các trường hợp biên:
    - Xe bán tải thùng thấp chuẩn có gắn khung giá sắt mở và kéo rơ-moóc (ví dụ `d19_037.jpg`): gán `car` cho riêng phần xe bán tải (ôm sát phần thân và khung giá gắn liền trên xe), bỏ hẳn rơ-moóc phía sau.
    - Xe bị rơ-moóc khung lưới che gần như toàn bộ phía sau khiến không thể xác định rõ xe kéo: bỏ hẳn cả rơ-moóc lẫn phần xe bị che.
    - Xe buýt cỡ lớn: bỏ hẳn, không quy đổi sang `truck`.
    - Các xe ở xa sát ngưỡng kích thước: chỉ giữ khi chiều cao đạt từ 16 px trở lên và còn phân biệt được hình dạng xe, bỏ các chấm tối mờ ở nền xa và ảnh phản chiếu trên kính lái/capo.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.611 | 0.724 | 0.724 | 0.724 | 0.777 | 0.308 | 0.748 |
| round0 | 20 | 0.647 | 0.846 | 0.673 | 0.750 | 0.815 | 0.433 | 0.692 |
| round1 | 35 | 0.772 | 0.841 | 0.755 | 0.796 | 0.875 | 0.634 | 0.808 |
| round2 | 50 | 0.801 | 0.840 | 0.806 | 0.823 | 0.883 | 0.707 | 0.813 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 47 / 6 / 0 / 9 / 12 | `d19_129.jpg` (`uncertainty = 0.9026`, `R10`) và `d19_086.jpg` (`uncertainty = 0.9024`, `R03`): ngược sáng/bóng râm đậm kết hợp dãy xe đỗ nối đuôi chồng lấp nhau (kể cả pickup tối màu và xe tải thùng trắng bị che một phần), khiến model tạo nhiều dự đoán độ tin cậy lưng chừng quanh 0,5, vừa sót xe trong vùng tối vừa thừa box trên vùng khó tách. |
| round2 | 15 / 15 | 33 / 3 / 0 / 4 / 7 | `d19_192.jpg` (`uncertainty = 0.7870`, `R08`) và `d19_008.jpg` (`uncertainty = 0.7531`, `R09`): ngã tư nhiều xe chạy cắt ngang chồng lấp nhau ở nền xa và có người đi bộ đứng gần cột đèn (`d19_192.jpg`); ngoài ra có 2 ảnh 0 box gợi ý (`d19_048.jpg`, `d19_061.jpg`, nhận điểm 0,5) đều xác nhận là ảnh trống sau khi rà soát. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - So với `baseline` COCO (`mAP50 = 0.611`, `Precision = 0.724`, `Recall = 0.724`, `F1 = 0.724`), model sau 2 vòng active learning (`round2`, 50 ảnh train) cải thiện rõ rệt trên cả 3 lớp và mọi chỉ số tổng thể: **`mAP50` tăng +0.190 lên `0.801`**, **`Precision` tăng +0.116 lên `0.840`**, **`Recall` tăng +0.082 lên `0.806`**, và **`F1` tăng +0.099 lên `0.823`**.
  - Theo từng lớp (AP50 ở `baseline` so với `round2`):
    - `car`: `0.777` -> `0.883` (+0.106); Precision `0.840` -> `0.857`, Recall `0.741` -> `0.847` (TP tăng từ 63 lên 72/85).
    - `truck`: `0.308` -> `0.707` (+0.399); Precision `0.200` -> `0.500`, FP giảm mạnh từ 12 xuống 3, Recall giữ 0.600 (3/5).
    - `pedestrian`: `0.748` -> `0.813` (+0.065); ở `round0` tụt tạm xuống `0.692` (TP = 0 ở ngưỡng 0,25 do chỉ có 3 box người trong 20 ảnh đầu), nhưng tăng mạnh trở lại ở `round1` (`0.808`) và `round2` (`0.813`), với `Precision = 1.000` (0 FP) và `Recall = 0.500` (4/8).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất là `truck` (+0.399 AP50, từ `0.308` lên `0.707`).** Lý do chính là sự lệch định nghĩa giữa COCO và guideline của bài lab: ở `baseline`, trọng số COCO thường nhận nhầm pickup, rơ-moóc hoặc xe buýt thành `truck` (gây 12 FP so với chỉ 5 GT, kéo Precision xuống `0.200`). Sau khi fine-tune trên nhãn đúng guideline, model học cách loại bớt các dự đoán thừa này nên FP giảm xuống còn 3 và AP50 nhảy vọt.
  - **Kém nhất ở `round2` vẫn là `truck` (`AP50 = 0.707`, `F1 = 0.545`), tiếp theo là `pedestrian` (`AP50 = 0.813`, `Recall = 0.500`, `F1 = 0.667`).** Nguyên nhân cốt lõi là dữ liệu train cực kỳ mất cân bằng: trong tổng 50 ảnh train (146 box), `car` chiếm tới 132 box, trong khi `truck` chỉ có **8 box** (5 ở `round0`, 2 ở `round1`, 1 ở `round2`) và `pedestrian` chỉ có **6 box** (3 ở `round0`, 1 ở `round1`, 2 ở `round2`). Quá ít ví dụ khiến model khó tổng quát hóa sang các kiểu xe tải và tư thế người đi bộ khác nhau.
- **Lỗi theo ID ảnh (trên `results/round2/test_predictions.csv` và `preview.jpg`, ngưỡng tin cậy 0,25):**
  - **Ví dụ bỏ sót (FN) — `d19_266.jpg`:** Bỏ sót 2 `pedestrian` (box `[279, 144, 298, 188]` và `[346, 136, 365, 184]`) là những người mặc đồ tối màu đang đứng/cúi sát cốp xe mở để chất hành lý. **Giả thuyết:** (1) Trang phục tối hòa lẫn vào nền bụi cây tối và thân xe đen, độ tương phản thấp; (2) Tư thế cúi người và bị che khuất một phần bởi cửa cốp và vali, khác với dáng người đứng thẳng đơn lẻ; (3) Toàn bộ tập train chỉ có 6 box `pedestrian`, chưa đủ đa dạng tư thế và bối cảnh. Ngoài ra, ở lớp `car`, nhiều lỗi bỏ sót rơi vào các xe nhỏ ở xa sát ngưỡng 16 px (ví dụ `d19_115.jpg`, `d19_214.jpg`).
  - **Ví dụ nhận nhầm (FP) — `d19_037.jpg`:** Model dự đoán `truck` (`conf = 0.273`, box `[158, 125, 400, 216]`) chồng khớp `IoU = 0.92` lên chiếc bán tải trắng gắn khung giá sắt đang kéo rơ-moóc (nhãn test là `car` theo guideline). **Giả thuyết:** Ở góc nhìn ngang toàn thân, kích thước lớn cùng khung giá sắt dài trên thùng khiến chiếc pickup rất giống xe tải chuyên dụng trong phân bố đặc trưng COCO gốc; với chỉ 8 box `truck` trong tập train, đầu phát hiện chưa tách dứt khoát ranh giới giữa pickup thùng thấp có giá (`car`) và xe tải (`truck`). (Lỗi nhầm lớp này cũng đồng thời làm mất 1 TP của lớp `car` trên cùng đối tượng.)
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ở **vòng 0**, ảnh được chọn phân tầng ngẫu nhiên đều trên cả 7 đoạn ghi nên mật độ vật thể thấp (trung bình **2,20 box/ảnh**, 4/20 ảnh trống), có nhiều khung hình đường vắng, ít chồng lấp.
  - Ở **vòng 1 và vòng 2**, cơ chế chọn theo độ bất định ưu tiên rõ rệt các khung hình khó và giàu thông tin hơn: vòng 1 đạt trung bình **4,13 box/ảnh** (0 ảnh trống), tập trung vào các đoạn giao thông phức tạp như `R07` (5 ảnh), `R03` (4 ảnh), `R08` (3 ảnh) có nhiều xe chồng lấp, bóng râm đậm hoặc đối tượng ranh giới `car`/`truck`. Nhờ bổ sung đúng các ảnh khó này, chỉ thêm 15 ảnh ở vòng 1 đã đẩy `mAP50` tăng mạnh `+0.125` (`0.647` -> `0.772`). Sang vòng 2, mật độ giảm còn **2,67 box/ảnh** (trong đó có 2 ảnh 0 box gợi ý là `d19_048.jpg`, `d19_061.jpg`), điểm bất định cao nhất giảm từ `0.9026` xuống `0.7870`, số box phải sửa/xóa/thêm trên pre-label đều giảm mạnh (`added`: 9 -> 4, `deleted`: 12 -> 7, `adjusted`: 6 -> 3), cho thấy pre-label ngày càng sạch hơn và công sức gán nhãn giảm dần.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - **Cỡ mẫu lớp hiếm quá nhỏ gây nhiễu lớn:** Bộ test chỉ có **5 box `truck`** và **8 box `pedestrian`**. Chỉ cần thay đổi 1 dự đoán đúng hoặc sai trên hai lớp này đã làm Recall/Precision/AP50 biến động 12–20% và kéo `mAP50` (trung bình không trọng số của 3 lớp) dịch chuyển đáng kể; do đó chênh lệch nhỏ giữa các vòng (như `round1` -> `round2` của `pedestrian` từ `0.808` lên `0.813`) chưa đủ ý nghĩa thống kê.
  - **Phạm vi bối cảnh hẹp:** 30 ảnh chỉ lấy từ 3 đoạn ghi (`R04`, `R05`, `R06`) với cùng góc camera hành trình, chủ yếu thời tiết khô ráo ban ngày. Điểm `mAP50 = 0.801` chỉ phản ánh độ phù hợp trên miền dữ liệu tương đồng, chưa chứng minh được hiệu năng khi gặp trời mưa, ban đêm, cao tốc hoặc góc camera khác.
  - **Rủi ro đánh giá lặp trên cùng một tập test:** Dùng chung 30 ảnh test qua mọi vòng là cần thiết để so sánh công bằng với cấu hình cố định, nhưng không thể dùng điểm test này để tinh chỉnh siêu tham số hay chọn ngưỡng vì sẽ gây quá khớp gián tiếp vào bộ test.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - **Dừng ở vòng `round2`** (tổng 50 ảnh train) vì đã hoàn thành đầy đủ quy trình 2 vòng active learning cốt lõi, cả 3 lớp đều vượt rõ rệt `baseline` (`mAP50 = 0.801`), và tốc độ cải thiện bắt đầu có dấu hiệu bão hòa (`+0.125` ở vòng 1 giảm còn `+0.029` ở vòng 2).
  - **Nếu có thêm 2 giờ, tôi sẽ:**
    1. Chạy tiếp **vòng 3** từ `selections/round3.txt` và `prelabels/round3.xml` đã sinh sẵn để kiểm tra xem `AP50 truck` và `Recall pedestrian` có tiếp tục cải thiện không.
    2. Bổ sung chiến lược chọn mẫu có trọng số cho lớp hiếm (`truck`, `pedestrian`) vì điểm bất định hiện tại vẫn bị chi phối bởi các khung hình nhiều `car` (chỉ thêm được tổng cộng 3 box `truck` và 3 box `pedestrian` trong suốt cả 2 vòng active learning).
    3. Tập trung tìm thêm các tình huống biên gây lỗi chính đã phát hiện (pickup gắn giá sắt, xe nhỏ 16–25 px và người đi bộ mặc đồ tối bị che một phần), đồng thời tách một tập validation nhỏ từ `pool` (không đụng bộ test) nếu muốn thử nghiệm mở khóa thêm tầng (`freeze` thấp hơn) hoặc tăng độ phân giải đầu vào cho vật nhỏ.
