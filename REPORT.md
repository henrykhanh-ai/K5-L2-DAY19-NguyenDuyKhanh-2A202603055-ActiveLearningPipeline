# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho baseline và cả 3 vòng. Cấu hình giữ nguyên mọi vòng: 50 epoch, imgsz 640, freeze 23. Train trên máy local (GPU RTX 3080 Laptop, ultralytics 8.4.215, torch 2.14.1).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh (đoạn ghi R04, R05, R06; mỗi đoạn 10 ảnh), 100 box: `car` 83, `truck` 7, `pedestrian` 10. 4 ảnh không có vật đạt tiêu chí (0 box): `d19_035`, `d19_068`, `d19_139`, `d19_267`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng gợi ý `al.py init --seed 42`, giữ nguyên không sửa tay. 20 ảnh trải đều 7 đoạn ghi có trong pool (R01, R02, R03, R07, R08, R09: 3 ảnh mỗi đoạn; R10: 2 ảnh), hai ảnh cùng đoạn cách nhau ≥ 3 giây. Nhãn vòng 0: `car` 36, `truck` 7, `pedestrian` 6; 4 ảnh 0 box (`d19_039`, `d19_155`, `d19_195`, `d19_278`). Lý do giữ gợi ý: ở vòng đầu tiên, tôi chưa có đủ thông tin để xác định ảnh nào có giá trị huấn luyện cao hơn. Việc chọn ngẫu nhiên giúp hạn chế thiên kiến chủ quan, tạo điểm xuất phát có thể tái lập để so sánh với phương pháp active learning ở các vòng sau. Nhược điểm là có thể chọn phải những ảnh ít thông tin, không có đối tượng hoặc không đại diện đầy đủ cho các lớp cần học.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không có. Áp dụng đúng bảng trong `docs/GUIDELINE.md` cho test và mọi vòng.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.652 | 0.796 | 0.780 | 0.788 | 0.849 | 0.235 | 0.873 |
| round0 | 20 | 0.752 | 0.820 | 0.820 | 0.820 | 0.881 | 0.509 | 0.866 |
| round1 | 35 | 0.771 | 0.815 | 0.880 | 0.846 | 0.894 | 0.508 | 0.912 |
| round2 | 50 | 0.782 | 0.822 | 0.880 | 0.850 | 0.898 | 0.586 | 0.862 |

Số TP / FP / FN theo lớp (ở conf 0,25, từ `results/<vòng>/metrics.json`):

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 67 / 8 / 16 | 4 / 11 / 3 | 7 / 1 / 3 |
| round0 | 72 / 7 / 11 | 4 / 10 / 3 | 6 / 1 / 4 |
| round1 | 76 / 12 / 7 | 4 / 7 / 3 | 8 / 1 / 2 |
| round2 | 74 / 12 / 9 | 5 / 5 / 2 | 9 / 2 / 1 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 29 / 26 / 1 / 9 / 10 | `d19_167` (0,948; 5 box ở conf 0,05), `d19_075` (0,936; 10 box), `d19_238` (0,931; 11 box). Vì sao model phân vân: nhiều xe ở xa, box nhỏ gần hoặc dưới ngưỡng 16 px; các vật chồng lên nhau; vật bị che, khuất nên không thấy rõ lớp. |
| round2 | 15 / 15 | 34 / 18 / 0 / 5 / 6 | `d19_088` (0,813; 10 box), `d19_107` (0,780; 6 box). Vì sao model phân vân: nhiều xe ở xa, box nhỏ gần hoặc dưới ngưỡng 16 px; các vật chồng lên nhau; vật bị che, khuất nên không thấy rõ lớp. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Baseline COCO → round2 (50 ảnh train): mAP50 0,652 → 0,782 (+0,130); `car` 0,849 → 0,898 (+0,049); `truck` 0,235 → 0,586 (+0,351); `pedestrian` 0,873 → 0,862 (−0,011). Mức tăng mAP50 qua từng vòng: +0,100 (round0), +0,019 (round1), +0,011 (round2). Nhận xét: train trên nhãn của tôi giúp nhiều nhất ở round0, vì đây là lần đầu tiên model được tiếp xúc với dữ liệu và quy tắc gán nhãn riêng của bài toán. Chỉ với 20 ảnh đầu tiên, mAP50 đã tăng 0,100. Mức tăng giảm dần vì model đã học được phần lớn những đặc điểm và quy tắc cơ bản ở vòng đầu tiên. Các vòng sau chủ yếu bổ sung những trường hợp khó và hoàn thiện khả năng nhận diện, nên lợi ích biên (marginal gain) có xu hướng giảm.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Cải thiện nhiều nhất: `truck` (+0,351 AP50; FP 11 → 5, TP 4 → 5 trên 7 box test). Kém nhất vẫn là `truck` (0,586). `pedestrian` dao động 0,873 → 0,866 → 0,912 → 0,862 dù TP tăng 7 → 9 (FP 1 → 2). Số box trong nhãn train: `truck` 7 + 9 + 3 = 19, `pedestrian` 6 + 3 + 5 = 14, `car` 36 + 53 + 49 = 138. Vì sao: `truck` tăng mạnh có thể vì model pretrained trên COCO chưa thích nghi với quy tắc phân loại `car` và `truck` trong bộ dữ liệu của tôi; quá trình fine-tuning giúp model điều chỉnh sự khác biệt này. Tuy nhiên, `truck` vẫn là lớp có hiệu suất thấp nhất do số lượng mẫu huấn luyện ít và tồn tại nhiều trường hợp khó phân biệt giữa hai lớp. `pedestrian` dao động vì số lượng mẫu train và test đều ít.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Theo model round2: **Bỏ sót** `d19_037`: pickup trắng có giá nóc, kéo rơ-moóc nhỏ, nhìn ngang, nhãn test `car` (156,124)–(399,211); model round2 không có dự đoán nào ≥ 0,25 trùng vật này (round0 gọi là `truck` conf 0,80; round1 gọi đúng `car` conf 0,57; round2 mất hẳn). Giả thuyết (nhập nhằng lớp): model gặp khó khăn trong việc phân biệt `car` và `truck` vì chiếc pickup có giá nóc và kéo rơ-moóc, mang đặc điểm hình thái của cả hai lớp. Qua các vòng huấn luyện, ranh giới phân loại của model có thể thay đổi, dẫn đến dự đoán từ `truck` sang `car` và cuối cùng không còn dự đoán nào vượt ngưỡng confidence 0,25. **Nhận nhầm** `d19_267`: cụm thùng rác ở lề phải (384,151)–(453,212) bị dự đoán là `truck` (conf 0,58); ảnh này không có box nào trong nhãn test; lỗi đã có từ round0 (conf 0,29). Giả thuyết: thùng rác có kích thước lớn, màu tối, hình khối chữ nhật và nằm ở vị trí gần đường giao thông; những đặc điểm này có thể tương đồng với một phần hình ảnh của truck. Việc lỗi lặp lại qua nhiều vòng cho thấy model có thể chưa học được cách phân biệt đối tượng này với phương tiện giao thông; cần kiểm tra tập train xem đã có đủ các hard negative tương tự hay chưa.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Theo nhãn đã duyệt: vòng 0 (tự chọn) 49 box / 20 ảnh, trung bình 2,5 box/ảnh, 4 ảnh 0 box; round1 (model chọn) 65 box / 15 ảnh, trung bình 4,3 box/ảnh (1–7), 0 ảnh 0 box; round2 57 box / 15 ảnh, trung bình 3,8 box/ảnh (0–8), 1 ảnh 0 box. Số box phải sửa (chỉnh + đổi lớp + thêm + xóa) giảm từ 46 (round1) xuống 29 (round2). Nhận xét: các ảnh được model lựa chọn ở round1 và round2 chứa nhiều đối tượng hơn so với round0. Những ảnh này thường có các trường hợp khó như phương tiện ở xa, đối tượng chồng lấn hoặc bị che khuất. Việc lựa chọn những ảnh có độ bất định cao giúp model tập trung học những trường hợp mà nó chưa nhận diện tốt, thay vì tiếp tục học những trường hợp đã quen thuộc. Số box cần chỉnh sửa giảm từ 46 xuống 29, tương đương giảm khoảng 37%. Đây là tín hiệu cho thấy chất lượng pre-label có thể đã được cải thiện.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Sau khi xem kết quả round0 và round2, tôi phát hiện 3 nhãn test sai so với hướng dẫn nhưng không sửa vì bộ test đã chốt: `d19_070` gán `car` nhưng xe là pickup lắp thùng dụng cụ chuyên dụng, đúng ra là `truck`; `d19_184` box `car` ở mép trái (0,130)–(24,173) thật ra là xe buýt, đúng ra phải bỏ; `d19_253` box `truck` (171,153)–(228,193) thật ra là xe con thể thao màu bạc, đúng ra là `car` (nếu theo đúng hướng dẫn, số `truck` vẫn là 7 = 7 + 1 (`d19_070`) − 1 (`d19_253`) nhưng có 2 box nằm sai vị trí, còn `car` là 82 = 83 − 1 (`d19_070`) − 1 (`d19_184`) + 1 (`d19_253`)). Ở round2, model dự đoán `truck` tại hai vị trí đầu (conf 0,32 và 0,44) và `car` tại `d19_253` (conf 0,92), nên các chỗ này bị tính là bỏ sót và nhận nhầm, dù ở `d19_070` và `d19_253` model đã dự đoán đúng lớp; ở `d19_184` cả nhãn và dự đoán đều sai. Vì tập test được lấy từ ba đoạn ghi hình R04–R06 mà model chưa từng thấy trong tập train và pool, phản ánh kết quả tốt hơn, ngoài ra có thể hạn chế rò rỉ dữ liệu. Hạn chế là test chỉ có 3 đoạn ghi nên kết quả chỉ nói về 3 khung cảnh đó. Ngoài ra, cần một tập test lớn hơn và có chất lượng nhãn tốt hơn để kiểm chứng kết quả. 
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi tạm dừng ở round2 vì mức tăng mAP50 đang giảm dần, trong khi tập test hiện tại chưa đủ lớn để đánh giá đáng tin cậy những cải thiện nhỏ. Nếu có thêm 2 giờ, tôi sẽ ưu tiên kiểm tra lại nhãn và mở rộng tập test, đặc biệt đối với hai lớp `truck` và `pedestrian`. Sau khi hoàn thiện, tôi sẽ đánh giá lại tất cả checkpoint trên cùng một tập test mới để xác định hiệu quả thực sự của từng vòng active learning.
