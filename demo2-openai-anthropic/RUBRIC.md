# Rubric — bài cá nhân

Giữ nguyên 4 gate và trọng số trong [README.md](README.md). Bằng chứng là code, log và artefact do học viên tạo; TA có thể hỏi trực tiếp. Public tests không bao phủ toàn bộ yêu cầu.

| Gate bắt buộc | Điểm | Phân bổ theo grader tham chiếu | Bằng chứng chính |
|---|---:|---|---|
| 1. Audit Validity | 25 | Nhãn 13; action 5; evidence 3; exclusions 4. Phần nhãn trừ 1 điểm mỗi nhãn sai, tối thiểu 0/13. | `reports/audit_60_trajectories.csv`, `reports/audit_exclusions.json`; ghi chú audit tay và giải thích trajectory. |
| 2. OFAT Attribution | 25 | Bảng 17; waterfall 4; nhận xét đúng ưu tiên #1 được 4. | `reports/ofat_attribution.csv`, `reports/waterfall_gap.png`, `reports/ofat_commentary.md`, log 4 run. |
| 3. Baseline Metrics | 25 | Reliability và CI 7; economics 6; metadata 1; failure bucket 7; Other ≤ 15% được 2; top 2 đúng được 2. | `reports/baseline_metrics.json`, `reports/failure_breakdown.csv`, `reports/failure_priority.csv`, log baseline. |
| 4. Frozen Manifest | 25 | Manifest hợp lệ 8; các trường so với tham chiếu 17. | `baseline_manifest.yaml`, kết quả preflight và file liên quan. |

Grader kiểm tra nhiều tiêu chí theo mức độ khớp đáp án; thiếu file hoặc sai nội dung có thể mất điểm tương ứng. Ngoài grader, đề gốc yêu cầu `reports/manual_audit_notes.md`, điền `TEAM NOTE` và có khả năng giải thích. Mức trừ cụ thể cho những thiếu sót này chưa được đề công bố: hỏi TA/key coach.

**Bonus:** đề gốc không nêu bài hay tiêu chí bonus nên hiện chưa có bonus được xác định. Nếu lớp công bố bonus, quy ước chung giới hạn tối đa 10 điểm cộng trên thang 100; điểm phát biểu/pitching không tự động là bonus bài lab.
