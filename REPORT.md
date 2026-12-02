# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603251
Link fork GitHub: https://github.com/trangtnh/K5-L2-DAY18-TaNgocHuyenTrang-2A202603251-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (macOS Apple Silicon M5) - GPU mps

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả từ lệnh `python scripts/lab.py labels`:

- Tập `test_real` (24 ảnh): 109 `car`, 32 `person` · so với gán sẵn: **giữ nguyên 141, chỉnh 0, thêm 0, xóa 2**.
- Tập `real_train` (30 ảnh): 137 `car`, 11 `person` · so với gán sẵn: **giữ nguyên 147, chỉnh 0, thêm 1, xóa 30**.

Lỗi phổ biến nhất của nhãn gán sẵn từ YOLO26x là nhận nhầm phần đầu/nắp capo của chính xe gắn camera ở sát cạnh dưới khung hình thành `car` (xảy ra trên `r019.jpg`, `r030.jpg` ở `test_real` và hàng loạt ảnh từ `r045.jpg` đến `r069.jpg` ở `real_train`), đồng thời bỏ sót một số xe ở xa như trên `r060.jpg` (đã bổ sung thêm 1 box `car`). Trường hợp khó quyết định khi rà là các xe đỗ nối đuôi ở rất xa hoặc bị tán cây/xe phía trước che khuất gần hết (chẳng hạn trên `r069.jpg` và `r028.jpg`), khi kích thước phần nhìn thấy nằm sát ngưỡng tối thiểu ~12×12 pixel nên cần phóng to để cân nhắc giữa việc giữ đúng quy tắc bỏ vật quá nhỏ hay gắn nhãn phần nhìn thấy.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 63.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 52.9 | 64.6 | 41.3 | 77.2 |
| synth_only | 36.4 | 45.7 | 27.1 | 99.8 |

Từ hàng `synth_only`, model đạt 99.8 AP50 trên tập mô phỏng nhưng giảm xuống chỉ còn 36.4 AP50 trên ảnh thật (chênh lệch **63.4 điểm AP50**), với Recall rất thấp là 27.7%. Khi mở [results/synth_only_misses.jpg](results/synth_only_misses.jpg), model bỏ sót hàng loạt xe đỗ san sát và bị che khuất một phần cũng như người đi bộ trong vùng bóng tối trên các ảnh như `r028.jpg`, `r020.jpg`, `r011.jpg`, `r015.jpg`, `r026.jpg` và `r032.jpg`. Sự chênh lệch này đến từ khác biệt rõ rệt giữa hai miền dữ liệu: ảnh thật chụp đường phố có ánh sáng gắt ngược nắng, bóng cây loang lổ, nhiễu chuyển động và cảnh đỗ xe dày đặc, trong khi ảnh mô phỏng từ CARLA có bề mặt 3D phẳng, mật độ xe thấp (trung bình dưới 1 `car`/ảnh trong `data/synth.csv`) và nhiều cảnh đêm, mưa, sương mù.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Quá trình thử nghiệm được tiến hành tuần tự từ trộn dữ liệu, lọc miền đến augmentation đơn giản, nâng cao và tinh chỉnh độ phân giải (đều cố định `seed=0`):

1. **`thu1` (30 thật + 200 synth ngẫu nhiên, 400 bước, imgsz 480)**:
   - *Giả thuyết*: Tập `real_train` chỉ có 11 nhãn `person`, nên bổ sung 200 ảnh mô phỏng (mỗi ảnh đều có `person`) sẽ giúp tăng AP50 cho lớp `person` và tổng thể.
   - *Kết quả*: AP50 thật tăng từ 52.9 (`real_only`) lên **54.2** (`car` giữ nguyên 64.6, `person` tăng từ 41.3 lên 43.8). Quan sát [results/thu1_batch.jpg](results/thu1_batch.jpg) thấy nhiều ảnh synth ban đêm/mưa (`train-s-01-0010.jpg`, `train-s-02-0075.jpg`) và xe buýt không gắn nhãn chiếm tỉ trọng lớn (200 so với 30 ảnh thật).
   - *Quyết định*: Giảm số ảnh synth xuống 100 ở `thu2` để ảnh thật không bị lấn át.

2. **`thu2` (30 thật + 100 synth ngẫu nhiên, 400 bước, imgsz 480)**:
   - *Giả thuyết*: Giảm từ 200 xuống 100 ảnh synth giúp tăng tỉ lệ ảnh thật (30:100) và số epoch đi qua tập thật (24 epoch thay vì 14 epoch).
   - *Kết quả*: AP50 thật tăng mạnh lên **57.8** (`car` 64.2, `person` nhảy vọt lên **51.3**). Trên [results/thu2_batch.jpg](results/thu2_batch.jpg), cảnh đêm mưa vẫn xuất hiện nhiều trong batch, nhưng ở [results/thu2_misses.jpg](results/thu2_misses.jpg) số người đi bộ bị sót giảm đáng kể.
   - *Quyết định*: Thử lọc riêng 100 ảnh synth ban ngày trời quang ở `thu3` để khớp điều kiện thời tiết của ảnh thật.

3. **`thu3` (30 thật + 100 synth lọc `night: 0, rain: 0, fog: 0`, 400 bước, imgsz 480)**:
   - *Giả thuyết*: Lọc bỏ ảnh đêm/mưa/sương trong 112 ảnh ban ngày trời quang của `data/synth.csv` sẽ thu hẹp khoảng cách miền so với ảnh thật ban ngày.
   - *Kết quả*: AP50 thật đạt **55.7** (`car` 63.6, `person` 47.8) — cao hơn `real_only` và `thu1`, nhưng thấp hơn `thu2` (57.8). Xem [results/thu3_batch.jpg](results/thu3_batch.jpg) cho thấy khi lọc điều kiện này, các ảnh synth dồn vào một số map có nhiều xe buýt chắn ngang khung hình và ít đa dạng tương phản/độ sáng hơn bộ ngẫu nhiên của `thu2`.
   - *Quyết định*: Quay lại lấy 100 ảnh synth ngẫu nhiên như `thu2` và bật augmentation đơn giản ở `thu4`.

4. **`thu4` (30 thật + 100 synth, bật augmentation đơn giản online, 400 bước, imgsz 480)**:
   - *Giả thuyết*: Bật lật ngang (`fliplr: 0.5`), biến đổi màu (`hsv_h: 0.015`, `hsv_s: 0.4`, `hsv_v: 0.4`), dịch chuyển (`translate: 0.1`) và thu phóng (`scale: 0.3`) sẽ giảm quá khớp trên 30 ảnh thật và giúp model bền với biến thiên ánh sáng.
   - *Kết quả*: AP50 thật tăng vọt lên **65.5** (`car` 68.5, `person` **62.6**, Recall 57.4%). Kiểm tra [results/thu4_batch.jpg](results/thu4_batch.jpg) thấy các ảnh thật như `r059.jpg`, `r046.jpg` sau khi lật/thu phóng vẫn giữ box ôm sát từng xe; [results/thu4_misses.jpg](results/thu4_misses.jpg) cho thấy xe ở cự ly gần trên `r015.jpg` và người đi bộ trên `r024.jpg` được phát hiện tốt hơn hẳn.
   - *Quyết định*: Thử bổ sung augmentation nâng cao offline ở `thu5`.

5. **`thu5` (giữ `thu4` + offline `copies: 1, apply_to: "synth", style: "fda", paste_car: 3, paste_person: 2`, 400 bước)**:
   - *Giả thuyết*: Dùng FDA chuyển phổ màu từ `real_train` sang ảnh synth và dán thêm vật thể nhỏ sẽ tăng mật độ vật thể và kéo màu sắc CARLA gần ảnh thật hơn.
   - *Kết quả*: AP50 thật đạt **64.8** (`car` tăng nhẹ lên **69.1**, nhưng `person` giảm xuống 60.6). Khi soi [results/thu5_augmented.jpg](results/thu5_augmented.jpg) và [results/thu5_batch.jpg](results/thu5_batch.jpg), phép `fda` tạo ra quầng màu sáng/cầu vồng bất thường trên các ảnh synth ban đêm/sương mù, một số vật dán bị đè lên thân xe buýt (`train-s-03-0020_c1.jpg`), đồng thời tổng số ảnh tăng lên 230 làm tỉ lệ ảnh thật giảm còn 30/230 và mỗi epoch bị rút xuống còn 14.
   - *Quyết định*: Bỏ `offline` FDA, cân bằng lại tỉ lệ thật/synth (`real: 3`, 600 bước) và thử augmentation nâng cao online (`mosaic`, `mixup`) ở `thu6`.

6. **`thu6` (90 thật `real=3` + 100 synth, thêm `mosaic: 0.5, mixup: 0.1`, 600 bước, imgsz 480)**:
   - *Giả thuyết*: Cân bằng số lượt ảnh thật (`90:100`) và dùng `mosaic`/`mixup` sẽ giúp model thấy ảnh thật thường xuyên hơn và học đa tỉ lệ tốt hơn.
   - *Kết quả*: AP50 thật đạt **64.5**, trong đó `car` đạt **70.1**, Recall lên 60.3% và Precision lên 83.3%, nhưng `person` giảm xuống 58.9. Trên [results/thu6_batch.jpg](results/thu6_batch.jpg), `mosaic` ghép 4 ảnh làm các đối tượng xa (như trên `r057.jpg`) bị thu nhỏ một nửa, gây bất lợi cho `person` vốn nhỏ sẵn.
   - *Quyết định*: Bỏ `mosaic`/`mixup`, giữ augmentation đơn giản, đặt `real=2` (60:100) và tăng độ phân giải đầu vào lên `imgsz=640` với `iterations=600` ở `thu7`.

7. **`thu7` (60 thật `real=2` + 100 synth, augmentation đơn giản, 600 bước, `imgsz: 640`)**:
   - *Giả thuyết*: Giữ nguyên kích thước vật thể không qua `mosaic` và tăng độ phân giải lên `640` giúp giữ chi tiết cho xe và người ở xa.
   - *Kết quả*: AP50 thật vọt lên **79.2** (`car` **76.7**, `person` **81.8**, Recall **68.1%**, Precision **88.9%**). Trên [results/thu7_batch.jpg](results/thu7_batch.jpg), các xe nhỏ ở xa trong `r069.jpg`, `r048.jpg`, `r057.jpg` và người đi bộ trong `r051.jpg` hiển thị rõ nét; trong [results/thu7_misses.jpg](results/thu7_misses.jpg), chỉ còn sót một số xe quá nhỏ/bị che khuất nhiều ở `r028.jpg` và `r019.jpg`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 52.9 | 64.6 | 41.3 | 52.5 | 75.5 | 77.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 36.4 | 45.7 | 27.1 | 27.7 | 95.1 | 99.8 |
| thu7 | 60+100+0 | 600 | 640 | 10 | 79.2 | 76.7 | 81.8 | 68.1 | 88.9 | 99.9 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 65.5 | 68.5 | 62.6 | 57.4 | 79.4 | 100.0 |
| thu5 | 30+100+100 | 400 | 480 | 10 | 64.8 | 69.1 | 60.6 | 56.0 | 76.0 | 100.0 |
| thu6 | 90+100+0 | 600 | 480 | 10 | 64.5 | 70.1 | 58.9 | 60.3 | 83.3 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 57.8 | 64.2 | 51.3 | 53.9 | 80.0 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 55.7 | 63.6 | 47.8 | 51.8 | 74.5 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 54.2 | 64.6 | 43.8 | 55.3 | 78.0 | 99.8 |

Cấu hình được chọn là **`thu7`** (`experiments/thu7.json`), đạt **79.2 điểm AP50** trên 24 ảnh `test_real`, cải thiện **+26.3 điểm AP50** so với baseline `real_only` (52.9), trong đó `car` tăng +12.1 điểm (64.6 lên 76.7) và `person` tăng +40.5 điểm (41.3 lên 81.8). Kết quả này cho thấy kết hợp hợp lý ảnh thật và một lượng vừa đủ ảnh mô phỏng (60 thật : 100 synth), áp dụng augmentation đơn giản (lật ngang, chỉnh HSV, dịch chuyển, thu phóng nhẹ) và tăng độ phân giải huấn luyện lên `imgsz=640` mang lại hiệu quả rõ rệt hơn nhiều so với việc dùng thuần một nguồn hoặc ghép ảnh gây thu nhỏ vật thể.

**Giới hạn của bằng chứng**: Tập `test_real` chỉ gồm 24 ảnh thật, trong khi chúng ta dùng chung đúng 24 ảnh này để đánh giá và tinh chỉnh liên tiếp qua 7 cấu hình (`thu1` đến `thu7`). Do kích thước tập đánh giá nhỏ, điểm AP50 cao trên `test_real` có nguy cơ một phần là do quá khớp (overfitting) vào phân bố hoặc nhiễu riêng của 24 ảnh đó, nên mức tăng khi chạy trên tập chấm riêng hoặc dữ liệu đường phố mới có thể thấp hơn mức +26.3 điểm quan sát được.
