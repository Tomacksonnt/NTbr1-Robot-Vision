---
name: model-routing-task-splitter
description: >-
  Decomposes complex, multi-step tasks into atomic micro-tasks using a Model
  Routing workflow (large model as Architect & Reviewer, small models via
  invoke_subagent as Workers). Use when the user submits a large or complex
  request that requires planning, multiple distinct implementation steps, or
  parallelizable sub-tasks. Do not trigger for simple one-off questions or
  trivial single-step edits.
---

# Model-Routing Task Splitter

Quy trình phân vai và băm nhỏ nhiệm vụ phức tạp để tối ưu độ chính xác và chi phí mô hình.

## 1. Phân vai mô hình (Model Routing)

- **Model lớn (Architect & Reviewer — phiên chính):**
  - Luôn đảm nhận việc phân tích yêu cầu, lập kế hoạch tổng thể (`Master Plan`), thiết kế cấu trúc/logic cốt lõi, phân bổ task, và kiểm duyệt + ghép nối kết quả cuối cùng.
- **Model nhỏ (Worker — subagent):**
  - Chỉ thực hiện các tác vụ đơn lẻ, cục bộ, không đòi hỏi suy luận sâu hay nắm toàn bộ ngữ cảnh dự án.
  - Khi thực thi thực tế, giao các micro-task độc lập qua `invoke_subagent` với `Model: "flash"` hoặc `Model: "flash_lite"` (chạy song song khi không phụ thuộc lẫn nhau).

## 2. Nguyên tắc băm nhỏ công việc (Atomic Decomposition)

- Luôn chia nhỏ yêu cầu thành các micro-task ở mức tối thiểu nhất có thể.
- Mỗi micro-task cho Model nhỏ chỉ được làm **DUY NHẤT 1 việc cụ thể** (ví dụ: viết 1 hàm đơn giản, định dạng 1 đoạn văn, chuyển đổi 1 cấu trúc dữ liệu, viết test case cho 1 trường hợp).
- Nếu một task vẫn còn **trên 2 bước xử lý logic**, bắt buộc phải băm nhỏ tiếp.

## 3. Ưu tiên độ chính xác (Accuracy First)

- Mỗi micro-task giao cho Model nhỏ **PHẢI** kèm theo:
  - **Đầu vào (Input)** chính xác.
  - **Đầu ra mong đợi (Expected Output)**.
  - **Ràng buộc (Constraints)** để Model nhỏ không bị "ảo giác" hoặc tự suy diễn.
- Luôn có bước **"Kiểm duyệt & Tích hợp"** ở cuối do Model lớn thực hiện để rà soát lỗi logic, lỗi ghép nối và đảm bảo chuẩn xác 100% trước khi trả kết quả.

## 4. Định dạng đầu ra bắt buộc khi kích hoạt Skill

Mỗi khi kích hoạt skill này cho một yêu cầu phức tạp, trình bày đúng 3 phần sau trước khi/trong khi thực thi:

### Phần 1: Master Plan (Model lớn)
- Mục tiêu, kiến trúc/logic cốt lõi, luồng phụ thuộc giữa các phần.

### Phần 2: Bảng danh sách Micro-tasks (Model nhỏ)

| ID | Nhiệm vụ tối thiểu | Input / Output | Tiêu chí đạt chuẩn |
| :--- | :--- | :--- | :--- |
| `T1` | (1 việc cụ thể duy nhất) | **Input:** ... <br> **Output:** ... <br> **Constraints:** ... | (Điều kiện kiểm tra đạt/không đạt) |

### Phần 3: Kế hoạch ghép nối & kiểm tra lỗi (Model lớn)
- Thứ tự ghép nối các kết quả `T1, T2, ...`
- Danh sách điểm cần kiểm duyệt (lỗi logic, xung đột kiểu dữ liệu/giao diện, edge cases, build/test xác nhận).
