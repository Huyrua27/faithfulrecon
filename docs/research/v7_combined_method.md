# Kết hợp ba hướng giảm floater do bất nhất trắc quang: hiệu chỉnh ảnh, mô hình ngoại hình trong huấn luyện, che sau huấn luyện

*Tài liệu nội bộ nhóm FaithfulRecon, 01/12/2026. Notebook thực hiện: `notebooks/colab_v7_combined.ipynb`.*

## 1. Ba thành phần

| Ký hiệu | Người phụ trách | Giai đoạn | Nội dung | Mã nguồn |
|---|---|---|---|---|
| **H** | Phát | trước huấn luyện | Hiệu chỉnh ảnh đầu vào: tầng cổ điển (gain toàn cục + cục bộ theo tương ứng RoMa v2), rồi mạng dự đoán lưới gain 5×5 có trọng số theo độ hỗ trợ tương ứng, trần +1 stop; ảnh tham chiếu giữ nguyên | nhánh `codex/photometric-harmonization`, `studies/photometric_harmonization` |
| **GC** | Huy | trong huấn luyện | GC-ILA: affine log theo view và kênh, giải dạng đóng mỗi bước, có gauge; bản bền vững có IRLS (Cauchy) và co rút về phép đồng nhất | notebook v6/v7, PATCH 5, 9 |
| **CAGS** | Huy | trong huấn luyện | Detector A+G ước lượng p_geo, điều biến cập nhật và chặn nhân bản (bản tối giản) | PATCH 8 |
| **POST** | Khải | sau huấn luyện | Bộ phân loại phân cấp đa view và lân cận, che top 0,5% Gaussian | nhánh `feature/tuankhai-floater-classifier`, `frecon/eval/floater.py` |

## 2. Các công trình liên quan đến việc ghép các tầng

| Công trình | Nội dung liên quan | Bài học cho thiết kế |
|---|---|---|
| CHROMA (Shin và cs., ICLR 2026, [arXiv 2507.15748](https://arxiv.org/abs/2507.15748)) | Hài hoà ngoại hình trước tái tạo bằng lưới bilateral theo view, căn theo một ảnh tham chiếu do người dùng chọn. Tác giả lập luận nên tách hài hoà khỏi tối ưu cảnh thay vì học embedding theo ảnh cùng lúc. | H là đúng loại phương pháp này (Phát đã dùng CHROMA làm đối chứng). Mọi tầng sau phải dùng **cùng ảnh tham chiếu**. |
| Unifying Appearance Codes and Bilateral Grids ([arXiv 2506.05280](https://arxiv.org/abs/2506.05280)) | Kết hợp mã ngoại hình toàn cục với lưới bilateral đa tỉ lệ; theo tác giả, cải thiện hình học (giảm floater) chủ yếu đến từ lưới đa tỉ lệ. | Thô trước, tinh sau: tầng toàn cục cộng phần dư cục bộ, mỗi tầng chỉ mô hình hoá phần còn lại của tầng trước. |
| Lumina-4DGS ([PMC12987166](https://pmc.ncbi.nlm.nih.gov/articles/PMC12987166)) | Mô-đun affine phơi sáng toàn cục cho auto-exposure và cân bằng trắng, cộng lưới bilateral đa tỉ lệ cho phần dư thay đổi theo không gian. | Cùng cấu trúc toàn cục và phần dư; phần dư được chính quy hoá về phép đồng nhất. |
| DAVIGS (AAAI 2025, [arXiv 2501.10788](https://arxiv.org/abs/2501.10788)) | Biến đổi affine theo pixel sinh từ đặc trưng nhất quán 3D; ablation cho thấy bỏ chính quy hoá biến đổi làm méo màu. | Tầng ngoại hình trong huấn luyện cần chính quy hoá mạnh về phép đồng nhất, nếu không sẽ hấp thụ cả màu cảnh. |
| Bilateral Guided Radiance Field Processing (SIGGRAPH 2024) | Lưới bilateral theo view mô phỏng ISP, có ràng buộc TV; lưới 1×1×1 suy biến thành affine toàn cục. | GC-ILA tương ứng với trường hợp lưới 1×1×1 trong miền log. |
| CoR-GS (ECCV 2024), TIDI-GS ([arXiv 2601.09291](https://arxiv.org/abs/2601.09291)), Clean-GS ([arXiv 2601.00913](https://arxiv.org/abs/2601.00913)) | Nhận diện và cắt Gaussian theo nhất quán đa view, theo điểm học được trong huấn luyện, hoặc dọn dẹp sau huấn luyện. TIDI-GS kèm cơ chế bảo vệ chi tiết tần số cao. | POST là bước dọn dẹp cuối, cần ngân sách nhỏ và kiểm tra góc nhìn xấu nhất (tiêu chí của Khải). |

Lưu ý: các bài 2506.05280, Lumina-4DGS, TIDI-GS và Clean-GS mới được đọc qua phần tóm tắt và trang kết quả tìm kiếm. Cần đọc toàn văn trước khi trích dẫn trong báo cáo.

Chưa tìm được công trình nào so sánh trực tiếp hai cách: hiệu chỉnh ảnh trước tái tạo, và mô hình ngoại hình trong huấn luyện, trên cùng dữ liệu bằng chỉ số hình học. Benchmark của Phát (cap so với GC-ILA, 6 scan chiếu sáng thật) là so sánh gần nhất. Đây là một đóng góp có thể nhắm tới.

## 3. Quy tắc ghép (thuật toán)

Đặt $I'_k$ là ảnh huấn luyện, $\hat I_k$ là ảnh kết xuất, $r$ là camera tham chiếu.

1. **Tầng 1, H (một lần, trước huấn luyện).** $\tilde I_k = H(I'_k)$, với $\tilde I_r = I'_r$. Tầng này xử lý phần lệch có cấu trúc không gian (5×5), dựa trên tương ứng đa view.
2. **Tầng 2, GC (mỗi bước).** Mất mát tính trên $\exp(a_k\log\hat I_k+b_k)$ so với $\tilde I_k$:
   - $(a_k,b_k)$ giải dạng đóng như GC-ILA.
   - **Gauge theo tham chiếu:** khi có H, gauge cố định $(a_r,b_r)=(1,0)$ thay vì trung bình hình học bằng 1. Đổi gauge bằng phép biến đổi màu cảnh $x' = a_r x + b_r$, nên $(a_k,b_k)\to(a_k/a_r,\;b_k-a_k b_r/a_r)$ (tham số `gc_anchor`). Nếu không làm vậy, H kéo màu cảnh về ảnh $r$ còn GC kéo về "trung bình" các ảnh: hai tầng mâu thuẫn và GC lại tạo sai lệch mới.
   - **Phần dư nhỏ, nên dùng bản bền vững:** sau H, sai lệch còn lại nhỏ. Bản `gcrs` (IRLS + co rút $\lambda_a,\lambda_b$) giữ hệ số gần phép đồng nhất khi không cần thiết, đúng nguyên tắc "phần dư chính quy hoá về đồng nhất" của các công trình ở mục 2. Bản nào được dùng làm `GC_MAIN` do tiêu chí G quyết định.
3. **Tầng 2', CAGS (song song với GC, chỉ khi pilot 2 đạt).** Rủi ro tính trên trạng thái mô hình, không phụ thuộc màu, nên không tương tác trực tiếp với H và GC. Detector được học trên trạng thái của run không có H. Nếu dùng trên dữ liệu đã qua H thì cần hiệu chỉnh lại ngưỡng; đây là điểm cần theo dõi ở 8d.
4. **Tầng 3, POST (sau huấn luyện).** Che top 0,5% theo bộ phân loại của Khải, trong tập Gaussian có đóng góp ở ít nhất một camera huấn luyện. Vì không cần huấn luyện lại, POST được áp lên mọi ô của thiết kế.

## 4. Thiết kế thực nghiệm và ablation

**Thiết kế giai thừa đầy đủ** trên {H, GC, POST}, thêm CAGS nếu pilot 2 đạt. Có $2^3=8$ ô huấn luyện; POST nhân đôi số ô mà không tốn thêm lượt huấn luyện. Mọi so sánh tính theo cặp (scan, seed).

| Track | Dữ liệu | Scan | Mức | Ô cần huấn luyện mới |
|---|---|---|---|---|
| S | nhiễu tổng hợp của nhóm | 63, 83, 65, 114 | none, P-A, P-C, P-AC | các ô có H (ảnh `<mức>_H` của Phát) |
| R | chiếu sáng thật DTU (nhiều nguồn sáng) | 105, 106, 110, 114, 118, 122 | `rl` (gốc: ảnh sạch `none`) | mọi ô (ảnh `rl`, `rl_H`, `none_H` của Phát) |

**Báo cáo (cell 8c, 8d):**
- hiệu ứng riêng của từng thành phần so với 3DGS gốc;
- tương tác từng cặp, tính bằng $(AB-A)-(B-\text{gốc})$: âm nghĩa là kết hợp tốt hơn cộng dồn;
- ô đủ mọi thành phần so với thành phần đơn tốt nhất của từng cặp;
- PSNR ảnh sạch của mọi ô;
- với POST: độ chính xác của mask (tỉ lệ Gaussian xa bề mặt), và so sánh với trục lớn nhất, ngẫu nhiên, detector A+G và oracle GT.

**Chỉ số:** $\Delta W_{\text{cov}}$, F-score và Chamfer (fm3), PSNR trên ảnh kiểm định sạch. Phát đo thêm độ sâu theo mm và độ mờ sớm (premature opacity) trên ảnh gốc của DTU. Hai bộ chỉ số nên được báo cáo song song ở track R.

**Tiêu chí đặt trước:** xem đầu notebook v7.

## 5. Quy ước trao đổi dữ liệu với Phát

- Nhóm xuất ra `faithfulrecon_store_mh/exchange/to_phat/scan<s>/<mức>/` (cell 5X):
  - 8 ảnh huấn luyện, tên file là mã camera DTU 001..049, bằng chỉ số IDR cộng 1;
  - `cameras.json` gồm camera huấn luyện, camera kiểm định và camera tham chiếu đề xuất (camera FPS đầu tiên).
- Phát trả về `exchange/from_phat/scan<s>/<điều kiện>/<mã camera>.png` với điều kiện `none_H`, `pa_H`, `pc_H`, `pac_H`, `rl`, `rl_H`, kèm `exchange/from_phat/scan<s>/meta.json` chứa `reference_camera`.
- **Cần Phát kiểm tra:**
  1. ánh xạ mã camera giữa bộ IDR của nhóm và DTU Rectified;
  2. ảnh IDR của nhóm tương ứng nguồn sáng nào, vì ảnh kiểm định của track R phải cùng nguồn sáng đó;
  3. mạng H có áp dụng được cho ảnh 400×300 có nền trắng hay cần ảnh gốc.

## 6. Rủi ro đã biết

- Dao động giữa các lần chạy lớn. Phát đo được chênh lệch tới 35 mm giữa hai lần chạy cùng seed; nhóm thấy chênh lệch tới 3 lần giữa hai seed. Vì vậy mọi kết luận dựa trên so sánh theo cặp và số cặp cùng chiều.
- H được chọn trên chính 6 scan của track R, nên track R không phải phép thử tổng quát hoá cho H. Track S và các scan còn lại của DTU mới là phép thử độc lập.
- Bộ phân loại của Khải học trên dữ liệu tổng hợp; trên 6 scan DTU (pipeline v2), PSNR trung vị không tăng (−0,035 dB). POST cần qua tiêu chí PSNR ảnh sạch.
