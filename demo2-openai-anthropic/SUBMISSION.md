# Hướng dẫn nộp bài cá nhân

Bài lab dành cho hai lớp L3A và L3B. Mỗi học viên tự hoàn thành và tự nộp một repo cá nhân trên LMS.

## Tên repo bài nộp

Đặt tên theo mẫu sau:

```text
K5-<L3A-hoặc-L3B>-Track3-Day20-HoTen-MSSV-AdvancedAgentEvaluationAndBenchmarking
```

Thay `<L3A-hoặc-L3B>` bằng lớp của mình, `HoTen` bằng họ tên không dấu, không khoảng trắng và `MSSV` bằng mã học viên. Các phần còn lại giữ theo mẫu. Tên bài là **Advanced Agent Evaluation & Benchmarking**.

## Nội dung nộp

Commit mã nguồn đã hoàn thành các TODO cùng các file dưới đây trong repo cá nhân, giữ nguyên đường dẫn:

```text
baseline_manifest.yaml
report_individual.md
reports/audit_60_trajectories.csv
reports/ofat_attribution.csv
reports/waterfall_gap.png
reports/failure_breakdown.csv
reports/manual_audit_notes.md
runs/
```

Giữ cả `slices/retail_dev_clean_task_ids.json` và các đầu ra pipeline trong `reports/`, đặc biệt `audit_exclusions.json`, `ofat_commentary.md`, `baseline_metrics.json` và `failure_priority.csv`: chúng phục vụ tái lập và/hoặc chấm tự động. Không nộp `.env`, khóa bí mật hoặc môi trường `.venv`.

## Nơi nộp và thời hạn

- Mỗi học viên tự nộp link repo cá nhân trên LMS bằng tài khoản của mình.
- Hạn commit và nộp là **23:59 cùng ngày làm lab**, múi giờ Việt Nam (Asia/Ho_Chi_Minh). Theo quy ước chung, nộp muộn bị trừ điểm.
- Cách tính điểm nộp muộn và quy định sửa sau deadline chưa được công bố trong repo; hỏi key coach.

## Kiểm tra trước khi nộp

1. Chạy `pytest` và các bước trong README, hoặc `python -m lab20 all --team <dinh_danh_ca_nhan>` sau khi hoàn thành TODO. Public tests chỉ kiểm tra một phần.
2. Kiểm tra `reports/preflight.json`, các artefact ở trên và kết quả pipeline; xử lý lỗi trước khi nộp. `--team` là tên tham số gốc, dùng định danh cá nhân.
3. Điền hai phần `TEAM NOTE` trong `report_individual.md`: giải thích các trajectory được yêu cầu và đề xuất cách sửa hai nhóm lỗi ưu tiên. Chạy lại `report` hoặc `all` không ghi đè báo cáo đã có TEAM NOTE: bản mới được ghi vào `report_individual.generated.md` để bạn đối chiếu (thêm `--force` nếu muốn ghi đè).
   `report` kiểm tra lại benchmark và slice (so với `PIN.json` và `SHA256SUMS`) ngay trước khi ghi; nếu bị sửa thì dừng và không tạo báo cáo. Bên chấm kiểm tra lại với bản pin gốc: bài có benchmark hoặc slice bị sửa sẽ bị 0 điểm và chuyển TA xem xét.
4. Kiểm tra ghi chú audit tay, manifest và log, bảo đảm repo/commit nộp đủ file, không có bí mật. Nộp link repo trên LMS và sẵn sàng giải thích kết quả với TA.
