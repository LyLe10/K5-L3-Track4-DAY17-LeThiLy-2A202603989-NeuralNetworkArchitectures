# Day 17 — Neural Network Architectures

**Sinh viên:** Lê Thị Ly — **MSSV:** 2A202603989

**Thiết lập:** MNIST, 55.000 ảnh train, CPU, PyTorch 2.15.0+cpu; classification 2 epochs, 13 lượt chạy. Accuracy tính theo %, SD mẫu theo điểm phần trăm (pp).

## 1. MLP và CNN

| Model | Params | Val acc (3 seeds, Mean ± SD) |
|---|---:|---:|
| Raw MLP | 50.890 | 95.23 ± 0.41 |
| CNN | 9.098 | 98.09 ± 0.11 |

CNN giảm 82.12% tham số và tăng val_acc 2.86 pp. Dùng chung kernel tại nhiều vị trí giúp giảm trọng số và khai thác quan hệ không gian cục bộ, khác với MLP dùng trọng số riêng cho từng vị trí đầu vào.

## 2. Pixel permutation (seed 0)

| Model | Val gốc → permute (%) | Test gốc → permute (%) |
|---|---:|---:|
| Raw MLP | 94.82 → 95.28 | 95.52 → 95.86 |
| CNN | 98.18 → 94.66 | 98.44 → 94.95 |

Hoán vị cố định giống nhau trên train/val/test phá vỡ quan hệ lân cận pixel, khiến CNN mất lợi thế đặc trưng cục bộ (val giảm 3.52 pp). MLP ít phụ thuộc quan hệ này; mức tăng 0.46 pp trên một seed chưa chứng minh hoán vị có lợi.

## 3. Thí nghiệm cải tiến (seed 0)

| Config | val_acc (%) | val_shift4 (%) | params | p95_ms | train_s |
|---|---:|---:|---:|---:|---:|
| CNN w8-flatten | 98.18 | 61.14 | 9.098 | 0.516 | 39.8 |
| CNN w8-flatten-aug2 | 97.86 | 90.56 | 9.098 | 0.442 | 24.5 |
| CNN w8-flatten-bn | 98.10 | 64.26 | 9.146 | 0.610 | 25.5 |
| LSTM default | 96.68 | 48.68 | 24.714 | 0.565 | 10.0 |

CNN gốc mất 37.04 pp khi dịch phải 4 pixel. Aug2 tăng val_shift4 29.42 pp mà không tăng tham số; BN tăng 3.12 pp. LSTM đọc ảnh theo chuỗi hàng, train nhanh hơn trong lần đo nhưng nhiều tham số hơn, accuracy và robustness thấp hơn CNN gốc.

## 4. Cấu hình cuối cùng

Chọn `cnn / w8-flatten-aug2`: val_acc seed 0 đạt 97.86%, vượt ngưỡng 98.18% − 0.50 pp = 97.68%, và val_shift4 cao nhất trong các cấu hình đạt ngưỡng (90.56%). Không dùng test để chọn.

| Metric (Mean ± SD, seeds 0/1/2) | CNN gốc | CNN Aug2 |
|---|---:|---:|
| Val acc (%) | 98.09 ± 0.11 | 97.93 ± 0.12 |
| Val shift4 (%) | 60.27 ± 1.48 | 89.69 ± 1.41 |
| Test acc (%) | 98.46 ± 0.09 | 98.50 ± 0.03 |
| Test shift2 (%) | 95.26 ± 0.72 | 97.79 ± 0.14 |
| Test shift4 (%) | 62.89 ± 1.54 | 91.15 ± 1.30 |
| Train (s) | 39.90 ± 1.55 | 24.17 ± 0.95 |
| P95 (ms) | 1.153 ± 1.222 | 0.484 ± 0.062 |

Aug2 giữ 9.098 tham số, tăng robustness rõ rệt; test accuracy gốc gần như không đổi. P95 là trung bình các P95 từng lượt; tải CPU có thể ảnh hưởng thời gian đo. **Rủi ro:** ảnh xoay, che khuất hoặc khác phân phối MNIST chưa được kiểm chứng, có thể làm giảm accuracy.

## 5. Bonus — Diffusion

TODO-A, D1, D2 hoàn thành; 5/5 attention/diffusion tests PASS (2 Mamba tests ngoài phạm vi). U-Net 349.633 tham số, seed 0, T=200, 3 epochs, 55.000 ảnh, CPU; train 868.9 s. Sampler `ddim_eta1`:

| Network calls | Thời gian/64 ảnh (s) | ms/call | Speedup |
|---:|---:|---:|---:|
| 200 | 22.60 | 113.0 | 1× |
| 20 | 2.29 | 114.5 | 9.87× |
| 5 | 0.55 | 109.9 | 41.09× |

Thời gian gần tỷ lệ với số lần gọi mạng. Quan sát [200 calls](samples_200.png) và [20 calls](samples_20.png) cho thấy nhiều chữ số rõ, nét tương đối liền; [5 calls](samples_5.png) còn nhiều nhiễu và nét đứt. Đề xuất 20 calls để cân bằng chất lượng–tốc độ (giảm 89.87% thời gian so với 200). Đây là đánh giá định tính trên 64 ảnh mỗi cấu hình, một seed, chưa có metric chất lượng định lượng.

*Nguồn số liệu: `results.csv`, `diffusion.csv` và ba ảnh sampling của lần chạy thực tế.*
