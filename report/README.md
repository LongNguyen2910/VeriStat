# Hướng dẫn Xuất PDF và In Báo cáo VeriStat

## 1. Cấu trúc thư mục
- `main.tex`: File chính chuẩn báo cáo in ấn (khổ A4, lề đóng gáy trái 3.5cm, trang bìa khung đôi, mục lục, danh mục bảng biểu, header/footer, đánh số trang La Mã & Ả Rập).
- `sections/part_b_theory.tex`: Phần B — Nền tảng Lý thuyết (B.1–B.5).
- `sections/part_c_exercises.tex`: Phần C — Bài tập Lý thuyết (C.1–C.4).
- `Makefile`: Hỗ trợ biên dịch nhanh 1 lệnh ra file `VeriStat_Report_Print.pdf`.

## 2. Chỉnh sửa thông tin trang bìa trước khi in
Mở `main.tex` (mục `5. THÔNG TIN TRANG BÌA`) và điền tên trường, khoa, giảng viên hướng dẫn nếu cần.

## 3. Cách xuất file PDF
### Cách A: Biên dịch trên máy (TeX Live / MiKTeX)
```bash
cd report
make
```
File đầu ra để mang đi in: `report/VeriStat_Report_Print.pdf`.
Để dọn file tạm sau khi biên dịch:
```bash
make clean
```

### Cách B: Dùng Overleaf (không cần cài LaTeX trên máy)
1. Nén toàn bộ thư mục `report/` thành file `.zip` và tải lên Overleaf (*New Project → Upload Project*).
2. Trong *Menu* của Overleaf:
   - **Main document**: chọn `main.tex`
   - **Compiler**: chọn `pdfLaTeX` (hoặc `XeLaTeX` đều tương thích).
3. Nhấn **Recompile** rồi tải PDF về.

## 4. Khuyến nghị thiết lập khi in
- **Khổ giấy**: A4 (`210 × 297 mm`).
- **Tỷ lệ (Scale)**: `100%` / `Actual Size` (không chọn *Fit to page* để giữ đúng lề đóng gáy 3.5cm).
- **In hai mặt (nếu cần)**: chọn *Flip on long edge* (lật cạnh dài).
