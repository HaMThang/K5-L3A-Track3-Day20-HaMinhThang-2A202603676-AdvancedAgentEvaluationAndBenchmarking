# Checkpoint tự học

Làm theo thứ tự; đặc tả từng TODO nằm trong docstring và bảng nhiệm vụ ở [README.md](README.md). `NotImplementedError` tại TODO là phần học viên cần hoàn thành.

| Checkpoint | Cần làm và sản phẩm | Cần hiểu | Tự kiểm tra |
|---|---|---|---|
| 0. Chuẩn bị | Cài dependencies theo lockfile, đọc policy và cấu trúc lab; đọc tay tối thiểu 5 trajectory và tạo `reports/manual_audit_notes.md` trước khi viết detector. | Vì sao checker cũ có thể sai; phân biệt pass/fail và bằng chứng. | Notes có ID, nhãn, trích dẫn; gồm ≥ 2 FAIL và ≥ 1 PASS có ≤ 2 user turn. |
| 1. Pre-flight | Hoàn thành 4 TODO; tạo `reports/preflight.json` bằng `python -m lab20 preflight`. | Budget cap, DB reset cho từng attempt, pilot và fallback. | Kiểm tra pin, checksum, lockfile, pilot và lý do fallback trong output. |
| 2. Audit | Hoàn thành Block 1; chạy `python -m lab20 audit`. | Replay write thành công, trạng thái cuối, nhãn và precedence; Cohen’s kappa và adjudication. | Xem `audit_60_trajectories.csv`, evidence, adjudication và `audit_exclusions.json`; tập sạch được tạo trong `slices/`. |
| 3. OFAT | Hoàn thành Block 2; chạy `python -m lab20 ofat`. | Chỉ thay một yếu tố mỗi bước; đối chiếu cùng task/trial; delta và gap. | Kiểm tra `ofat_attribution.csv`, waterfall, commentary và log run 0–3. |
| 4. Baseline | Hoàn thành phần metrics và failures của Block 3; chạy `python -m lab20 baseline`. | `pass^1`, `pass^k`, confidence interval, retries, cost, latency và nhóm failure. | Xem `baseline_metrics.json`, `failure_breakdown.csv`, `failure_priority.csv`; kiểm tra Other ≤ 15%. |
| 5. Đóng băng và nộp | Hoàn thành manifest; chạy `python -m lab20 manifest --team <dinh_danh_ca_nhan>` rồi `python -m lab20 report`; bổ sung TEAM NOTE. | Vì sao cần snapshot, hash, giao thức và budget cap cố định; giải thích kết quả. | Chạy `pytest`, đối chiếu [SUBMISSION.md](SUBMISSION.md) và [RUBRIC.md](RUBRIC.md). Nếu `report_individual.md` đã có TEAM NOTE, chạy lại report sẽ giữ nguyên file và ghi bản mới vào `report_individual.generated.md` (dùng `--force` để ghi đè). |

File `calibration/peer_audit_6.csv` là dữ liệu peer audit có sẵn để thực hành adjudication; bài cá nhân không yêu cầu tự tìm đồng đội.
