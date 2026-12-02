# VeriStat — Tác tử Phân tích Số liệu Thống kê Kinh tế – Xã hội Việt Nam

**VeriStat** (Đề tài 18 — Môn Học máy cơ bản) là hệ thống tác tử mô hình ngôn ngữ lớn (LLM Agent) tự cài đặt **từ đầu bằng Python thuần + NumPy** (không dùng LangChain/LangGraph/LlamaIndex), có khả năng tra cứu tài liệu, truy vấn SQL chỉ đọc và thực thi Python trong sandbox cô lập không mạng để trả lời câu hỏi thống kê với **đáp số kiểm chứng được**.

---

## 1. Kiến trúc & Phương pháp suy luận

Hệ thống so sánh 5 phương pháp dưới cùng ngân sách token trên mô hình mã nguồn mở (`Qwen/Qwen2.5-7B-Instruct-AWQ` qua vLLM):

1. **Single Prompt:** 1 lượt gọi LLM không công cụ (đường cơ sở).
2. **ReAct ($n=1$):** Vòng lặp `Thought → Action → Observation` ($\le 8$ bước, $\le 60\text{s}$) với 3 công cụ (`search_docs`, `query_table`, `run_python` sandbox 3 lớp).
3. **Self-Consistency (SC):** Lấy mẫu $n \in \{3, 5, 8\}$ quỹ đạo ReAct, gom cụm đáp án và bỏ phiếu đa số (kèm biến thể dừng sớm theo Định lý B.5).
4. **Best-of-*n* + Hybrid Verifier:** Chấm điểm quỹ đạo bằng bộ kiểm chứng 2 tầng (Tầng 1 luật tất định + Tầng 2 LLM-as-a-Verifier) với chế độ `argmax` và ngưỡng hiệu chỉnh $\tau^\star$.
5. **MCTS-UCT:** Tìm kiếm cây mức từng bước ($d_{\max}=6, k=2, c=\sqrt{2}$) với heuristic Tầng 1 ở nút trung gian, Hybrid Verifier ở nút kết thúc và trần `token_budget` cứng.

---

## 2. Cấu trúc kho mã nguồn

```text
VeriStat/
├── pyproject.toml           # Quản lý gói & phiên bản (uv / Python 3.12+)
├── src/veristat/
│   ├── data/                # ETL số hóa PDF/Excel, admin_mapping, benchmark_gen, C.4 taxonomy
│   ├── tools/               # search_docs (FTS5), query_table (SQLite ro), run_python (sandbox)
│   ├── llm/                 # VLLMClient, MockLLMClient, SQLiteLLMCache, TaskCheckpoint
│   ├── agents/              # single_prompt, react, sc, best_of_n, mcts, environment
│   ├── verifier/            # Hybrid Verifier (tier1_rules + tier2_llm)
│   ├── eval/                # Khung đánh giá & tính metrics
│   └── cli.py               # CLI chạy thử 1 câu hỏi thống kê
├── data/                    # 32 CSV sạch, benchmark (dev_30 + benchmark_400), Datasheets
├── scripts/                 # build_db.py, gen_benchmark.py, run_eval.py, plot_results.py, verify_theory_c.py
├── demo/                    # Ứng dụng demo Streamlit (demo/app.py)
├── notebooks/               # Notebook chạy thực nghiệm vLLM trên Google Colab Pro
├── tests/                   # Bộ unit test chạy cục bộ trên CPU
└── docs/                    # Thiết kế hệ thống, MODEL_CARD.md, error_taxonomy_50.csv, AI_USAGE_LOG.md
```

---

## 3. Tái lập nhanh (Quickstart)

### Bước 1: Cài đặt môi trường
```bash
uv sync
source .venv/bin/activate
```

### Bước 2: Dựng CSDL thống kê `veristat.db` (~1 giây từ 32 CSV sạch)
```bash
python scripts/build_db.py \
  --selection data/table_selection.yaml \
  --out data/processed/veristat.db \
  --from-csv data/interim/tables \
  --no-csv
```
> Xem chi tiết kiểm định chất lượng dữ liệu, tái tạo từ PDF/Excel gốc và sinh lại bộ benchmark tại **[`data/README.md`](data/README.md)**.

### Bước 3: Chạy bộ unit test (CPU cục bộ)
```bash
pytest -v
```

### Bước 4: Chạy thử Tác tử qua CLI hoặc giao diện Demo
```bash
# Chạy thử CLI không cần GPU (dùng MockLLM)
python -m veristat.cli "Tốc độ tăng trưởng dân số trung bình cả nước 2020-2024?" --mock

# Chạy CLI kết nối server vLLM thật
python -m veristat.cli "Top 5 tỉnh có mật độ dân số cao nhất năm 2024?" --vllm-url http://localhost:8000/v1

# Chạy ứng dụng demo Streamlit
streamlit run demo/app.py
```

### Bước 5: Chạy đánh giá, vẽ biểu đồ & kiểm chứng lý thuyết Phần C
```bash
# Kiểm chứng số học độc lập cho Bài tập C.1 - C.3
python scripts/verify_theory_c.py

# Đánh giá & xuất biểu đồ đường cong độ chính xác theo ngân sách token
python scripts/run_eval.py --help
python scripts/plot_results.py --help
```

---

## 4. Tài liệu & Hiện vật chính

- **Dữ liệu & Tái lập CSDL:** [`data/README.md`](data/README.md), [`data/datasheet-1.md`](data/datasheet-1.md), [`data/datasheet-2.md`](data/datasheet-2.md)
- **Thiết kế hệ thống:** [`docs/DESIGN.md`](docs/DESIGN.md), [`docs/AGENT_AND_SANDBOX_DESIGN.md`](docs/AGENT_AND_SANDBOX_DESIGN.md), [`docs/SON_DESIGN_AND_CONTRACT.md`](docs/SON_DESIGN_AND_CONTRACT.md)
- **Model Card & Khai báo AI:** [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`docs/AI_USAGE_LOG.md`](docs/AI_USAGE_LOG.md)
- **Phân loại lỗi C.4 (50 vết thực thi):** [`docs/error_taxonomy_guide.md`](docs/error_taxonomy_guide.md), [`docs/error_taxonomy_50.csv`](docs/error_taxonomy_50.csv)
