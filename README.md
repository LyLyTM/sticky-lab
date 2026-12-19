# sticky-lab — Bước dính chính xác cho chuyển động Brown tường dính

Mô phỏng và kiểm chứng bài báo **“A sticky step: an Euler–Maruyama-type
method for sticky Brownian motion”** (Hieu Nguyen, Jean-Luc Thiffeault,
arXiv:2612.28963, nộp 17/12/2026).

## Bài toán

Hạt khuếch tán trên nửa trục `[0, ∞)` với hệ số khuếch tán `D` và tường
dính tại `x = 0`: hạt ở lại tường một khoảng thời gian dương rồi quay về
bulk, nên luật chuyển đổi có **nguyên tử xác suất tại tường** cộng mật độ
trong bulk. Với độ dài dính `β`:

- mật độ bulk `p(t,x|y) = g_t(x−y) − g_t(x+y) + μ_t(x+y)/β` (`x > 0`),
- xác suất ở tường `P(t|y) = μ_t(y)`,
- `μ_t(z) = exp(z/β + Dt/β²) erfc(z/(2√(Dt)) + √(Dt)/β)`, `g_t` là nhân
  nhiệt phương sai `2Dt`.

Ý tưởng trung tâm của bài báo: **một bước dính chính xác với mọi độ dài
bước `h`** (Thuật toán 1) — rút điểm cuối Gaussian `W`, kiểm tra chạm
tường bằng cầu Brown `P(chạm | W) = exp(−yW/(Dh))`, nếu chạm thì phản xạ
`|W|` rồi **kéo ngược về tường một khoảng mũ trung bình `β`**, chạm tường
thì dính tại 0. Với drift hằng số, Thuật toán 3 rút thêm cực tiểu đường đi
và vẫn chính xác. Hệ số biến thiên: Lie splitting (Thuật toán 2) hội tụ
yếu bậc 1 cho hàm kiểm tra trơn tương thích; xác suất tường không nằm
trong định lý nhưng quan sát bậc gần 1, trong khi sơ đồ
Jiang–Holmes–Cerfon (J–HC) chỉ khoảng 1/2.

## Cài đặt trong repo

- `sticky_lab/core.py` — luật giải tích làm oracle (`μ_t`, mật độ, CDF,
  kỳ vọng bằng cầu phương, thời gian chiếm tường), bước chính xác
  Alg 1/Alg 3, Lie/Strang/jointly-frozen splitting, sơ đồ J–HC (dựng lại
  từ công thức `λ(x)` bài báo trích trong phụ lục, khớp trường hợp tại
  tường và `λ(r) = 1`), baseline phản xạ/kẹp/hấp thu, lattice walk
  Bou-Rabee–Holmes-Cerfon (Gillespie), bước nửa không gian Alg S1.
- `tests/test_core.py` — 28 test `unittest`.
- `benchmarks/bench_sticky.py` — benchmark 15 bảng (~6 phút).

Chạy:

```bash
python3 -m unittest discover -s tests
python3 benchmarks/bench_sticky.py
```

## Phát hiện chính (số liệu benchmark, D = β = T = 1 trừ khi ghi khác)

1. **Bước chính xác khớp luật giải tích ở mọi `h`** kể cả `h = 1` và
   `h = 4`: xác suất tường, `E[e^{−X}]`, `E[X]` lệch ≤ 0,0015 so oracle
   cầu phương, KS ≤ 0,0015. Chia 1 bước thành 1000 bước nhỏ cho cùng
   luật (tường 0,345–0,347, exact 0,3455) — không có sai số rời rạc,
   chỉ còn sai số lấy mẫu.
2. **Kiểm tra chạm tường là phần không bỏ được**: bỏ bridge test (chỉ
   kéo ngược khi điểm cuối ≤ 0) làm xác suất tường tụt 0,346 → 0,172 ở
   `h = 1` và vẫn 0,217 ở `h = 1/16` — đường đi chạm tường rồi quay ra
   chiếm phần lớn nguyên tử. Baseline kẹp `max(W,0)` cho tường 0,363 ở
   `h = 1` (gần đúng do may mắn) nhưng sụp 0,123 ở `h = 1/16`; phản xạ
   cho 0; hấp thu cho 0,723 (đúng xác suất chạm `erfc`, gấp đôi đáp án).
3. **Giới hạn β đúng hai đầu**: β = 0,001 tường 0,0004 (phản xạ),
   β = 100 tường 0,474 tiến về xác suất chạm 0,4795 (hấp thu giữ lại).
4. **Rời tường tỉ lệ √h**: `1 − μ_h(0)` khớp `√(4Dh/π)/β` tới 0,3% tại
   `h = 1e-5`; J–HC rời tường ít hơn theo đúng tỉ lệ `√(π/6) ≈ 0,724`
   (đo 0,724–0,729) — cùng bậc √h, sai hệ số, và đó là nguồn sai số
   bậc 1/2 của nó ở xác suất tường.
5. **J–HC**: sai số tường âm (thiếu nguyên tử) và có cao nguyên tiền
   tiệm cận: xuất phát tại tường sai số ≈ −0,007…−0,008 gần như không
   giảm suốt `h = 2^-4…2^-8`, chỉ dưới `2^-9` mới tụt (−0,0017 tại
   `2^-10`); từ bulk `y = 0,5` dốc fit 0,36. Hàm trơn hội tụ nhanh hơn
   hẳn (dốc 0,71–0,73 trên dải đo, tiến về 1) — đúng bức tranh bài báo:
   bậc 1 cho hàm trơn, ~1/2 cho xác suất tường, và dải bước thực dụng
   nằm trước vùng tiệm cận.
6. **Drift hằng số**: Alg 3 một bước khớp Lie bước mịn; sai số tường của
   Lie giảm bậc 0,94 (b = −1), 0,99 (b = +1), 0,86 (b = −2) — khớp tuyên
   bố “bậc cục bộ gần 1” của bài báo dù định lý không bao phủ xác suất
   tường. Hàm tương thích `φ = e^{−x}` tại b = 2: sai số Lie đã ở mức
   nhiễu lấy mẫu (≤ 0,003) ngay từ `h = 1/4`, trong khi b = −1 (không
   tương thích) sai số 0,027 → 0,0007 bậc 0,86.
7. **β nhỏ làm bậc tường suy giảm** khi `h > β²/D`: β = 0,01 sai số
   tương đối lớn và dốc log-log chỉ ~0,45 trên dải đo, β = 1 dốc ~0,9 —
   đúng cơ chế thang `β²/D` bài báo mô tả.
8. **Hệ số biến thiên** `D(x) = 1 + 0,5 sin x` trên `[0,3]`: Lie và
   Strang sai số tường ≤ 0,002 ngay `h = 1/16`; jointly frozen tệ hơn
   rõ (+0,013 tại `h = 1/16`, giảm chậm) — khớp kết luận “không lợi thế
   nhất quán” của bài báo, ở đây còn thua hẳn.
9. **Lattice walk** sai số tường dương đúng dự đoán nửa ô
   `Δx·p(T,0)/2` (Δx = 1/16: đo +0,0108, dự đoán +0,0108) nhưng tốn
   ~350 bước nhảy/hạt so 1 bước chính xác; cân bằng của nó lệch
   `(β + Δx/2)/(β + L)` thay vì `β/(L + β)`.
10. **Cân bằng**: bước chính xác + gấp tường xa cho tỉ lệ tường dài hạn
    khớp `β/(L+β)` (0,335 so 0,333; 0,110 so 0,111). Với drift b = −1
    trên `[0,2]`, Alg 3 cho sai số dừng +0,0002 trong khi Lie
    `h = 1/16` sai −0,021 — tái lập đúng con số bài báo (−0,020 →
    −0,0014, phần còn lại do tường xa).
11. **Chi phí**: bước chính xác ~63 ns/bước-hạt (numpy vector hoá), J–HC
    ~41 ns, tỉ lệ 1,5 — cùng bậc với đo MATLAB của bài báo (1,45), đổi
    lại loại bỏ hoàn toàn sai số rời rạc ở hệ số hằng.
12. **Nửa không gian (Alg S1)**: thời gian bulk trung bình khớp
    `1 − ∫μ_s ds` tới 0,001; phương sai tiếp tuyến `= 2D·E[thời gian
    bulk]` khi `D_s = 0` và `= 2Dh` khi `D_s = D` — hạt dính tại tường
    thì đứng yên theo phương tiếp tuyến đúng phần thời gian ở tường.

## Giới hạn

- Sơ đồ J–HC là bản dựng lại từ các dữ kiện bài báo nêu (công thức
  `λ(x)`, trường hợp tại tường, lớp hoạt động `√(6Dh)`, phản xạ lồng);
  một biến thể dựng lại khác (điểm cuối đều trong lớp) cho sai số không
  triệt tiêu nên bị loại — biến thể giữ lại hội tụ đúng bậc kỳ vọng.
- Số liệu Monte Carlo có sai số lấy mẫu ~0,001 ở 200–300k hạt; dốc
  log-log chỉ fit trên điểm sai số vượt ngưỡng nhiễu.
- Chưa cài: lưới PDE tham chiếu cho hệ số biến thiên (tham chiếu hiện
  tại là Lie bước rất mịn), moment-matching Peters–Barenbrug, tường
  cong/nhiều chiều ngoài nửa không gian phẳng.

## English summary

Simulation lab for Nguyen & Thiffeault's exact sticky step
(arXiv:2612.28963): Algorithm 1 (Gaussian endpoint + Brownian-bridge
contact test + exponential pull-back) reproduces the analytic sticky
transition law at any step size; Algorithm 3 stays exact under constant
drift; Lie splitting shows near-first-order wall-probability convergence
while the Jiang–Holmes-Cerfon scheme is about half order, driven by its
`sqrt(pi/6)` wall-leaving coefficient. Includes ablations, lattice-walk
and half-space comparisons, 28 unit tests and a 15-table benchmark.
