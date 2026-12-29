# Hướng dẫn huấn luyện NTbr1 (80 lớp MS COCO 2017) trên Kaggle T4x2 & Google Colab

Tài liệu tóm tắt quy trình huấn luyện **NTbr1** (`B2-Net-S`, `640x640`, lấy mẫu cân bằng 1/2 MS COCO 2017 với `seed=20261228`), tự động chuyển tiếp qua lại (**cross-resume**) giữa **Kaggle T4x2** và **Google Colab**, rồi chạy suy luận bằng C++20 CLI tại máy cục bộ.

---

## 1. Thành phần trong `dist/ntbr1_cloud/`

- `NTbr1_code_bundle.zip`: Mã nguồn `python_trainer` (`b2_model`, `training`, `remote`, `auto_dataset`), preset `configs/presets/ntbr1_coco80.yaml`, các config `configs/models/b2net_*.yaml`, và `schemas/*.json`.
- `kaggle/NTbr1_Kaggle_T4x2.ipynb`: Notebook chạy trên Kaggle 2x T4 (`DataParallel`, `max_session_hours=11.0`).
- `kaggle/ntbr1_kaggle_kernel.py` + `kaggle/kernel-metadata.json`: Script đẩy kernel qua Kaggle CLI (`kaggle kernels push`).
- `colab/NTbr1_Colab_Train.ipynb`: Notebook chạy trên Google Colab (mount Drive, tải COCO 2017 qua `aria2c`, `max_session_hours=11.0`).

---

## 2. Chạy trên Kaggle (GPU T4 x2)

### Cách A: Chạy bằng Notebook trên web Kaggle
1. Tạo một **Private Dataset** trên Kaggle (ví dụ `<KAGGLE_USERNAME>/ntbr1-code-bundle`) và upload file `NTbr1_code_bundle.zip`.
2. Tạo Notebook mới, chọn **File -> Import Notebook** và tải lên `kaggle/NTbr1_Kaggle_T4x2.ipynb`.
3. Trong mục **Settings**:
   - **Accelerator**: chọn **GPU T4 x2** (tự động kích hoạt `DataParallel` trên 2 GPU).
   - **Internet**: bật ON (nếu cần cài gói bổ sung).
4. Trong mục **Add Input**, gắn cả 2 dataset:
   - `awsaf49/coco-2017-dataset`
   - Private dataset chứa `NTbr1_code_bundle.zip`
5. Bấm **Run All** hoặc **Save & Run All (Commit)**. Khi hết 11 giờ, kernel tự lưu `checkpoints/NTbr1_last.pt`, `NTbr1_progress.json`, `NTbr1.onnx` và `NTbr1_meta.json` vào `/kaggle/working/`.

### Cách B: Đẩy kernel qua Kaggle CLI
1. Mở `kaggle/kernel-metadata.json`, thay `<KAGGLE_USERNAME>` bằng username Kaggle thật của bạn và thêm slug dataset chứa `NTbr1_code_bundle.zip` vào `dataset_sources` (ví dụ `["awsaf49/coco-2017-dataset", "<KAGGLE_USERNAME>/ntbr1-code-bundle"]`).
2. Chạy `kaggle kernels push -p dist/ntbr1_cloud/kaggle`.

### Cách C: Đẩy, theo dõi và tải output tự động bằng CLI `kaggle_ntbr1_ctl.py`
Từ thư mục dự án `D:\NamTrung\CodeC++\CLB_RIOT\B2_ObjectDetection`:
```powershell
# Đẩy bundle & khởi chạy Kaggle GPU T4x2
python python_trainer/scripts/kaggle_ntbr1_ctl.py push --token-file "D:\NamTrung\CodeC++\CLB_RIOT\Kaggle\Kaggle_api.txt"

# Xem trạng thái kernel
python python_trainer/scripts/kaggle_ntbr1_ctl.py status --token-file "D:\NamTrung\CodeC++\CLB_RIOT\Kaggle\Kaggle_api.txt"

# Tải kết quả (NTbr1.onnx, NTbr1_meta.json, NTbr1_last.pt, NTbr1_best.pt, NTbr1_progress.json, log)
python python_trainer/scripts/kaggle_ntbr1_ctl.py fetch --token-file "D:\NamTrung\CodeC++\CLB_RIOT\Kaggle\Kaggle_api.txt"

# Tiếp tục train từ checkpoint mới nhất (từ Colab hoặc phiên trước)
python python_trainer/scripts/kaggle_ntbr1_ctl.py push --token-file "D:\NamTrung\CodeC++\CLB_RIOT\Kaggle\Kaggle_api.txt" --resume-ckpt "runs\kaggle_ntbr1\checkpoints\NTbr1_last.pt"
```

---

## 3. Chạy trên Google Colab

1. Tạo thư mục `MyDrive/ntbr1_cloud/` trên Google Drive và upload `NTbr1_code_bundle.zip` vào đó.
2. Mở `colab/NTbr1_Colab_Train.ipynb` trên Google Colab, chọn **Runtime -> Change runtime type -> GPU (T4 / L4 / A100)**.
3. Chạy **Runtime -> Run all**:
   - Tự mount Google Drive và giải nén an toàn `NTbr1_code_bundle.zip`.
   - Tự tải MS COCO 2017 vào `/content/coco2017` bằng `aria2c`.
   - Tự kiểm tra `NTbr1_last.pt` trên Drive để resume, chạy tối đa `11.0` giờ và đồng bộ `NTbr1_last.pt`, `NTbr1_best.pt`, `NTbr1_progress.json`, `NTbr1.onnx`, `NTbr1_meta.json` ngược về Drive.

---

## 4. Cross-Resume giữa Kaggle T4x2 <-> Google Colab

Cả Kaggle và Colab đều dùng chung bộ tham số lấy mẫu (`sample_fraction=0.50`, `seed=20261228`, `max_empty_background_ratio=0.05`) và lưu checkpoint đã bỏ tiền tố `module.` (`strip_module_prefix`, tương thích `weights_only=True`):

- **Kaggle T4x2 -> Colab**:
  1. Tải `NTbr1_last.pt` (trong `/kaggle/working/checkpoints/`) và `NTbr1_progress.json` từ output của Kaggle.
  2. Đặt `NTbr1_last.pt` vào `MyDrive/ntbr1_cloud/checkpoints/NTbr1_last.pt` trên Google Drive.
  3. Chạy `colab/NTbr1_Colab_Train.ipynb` — `discover_resume_checkpoint` tự tìm `NTbr1_last.pt`, đối chiếu `subset_sha256` trong `NTbr1_progress.json` / checkpoint và huấn luyện tiếp từ `epoch + 1`.
- **Colab -> Kaggle T4x2**:
  1. Upload `NTbr1_last.pt` từ Drive (`MyDrive/ntbr1_cloud/checkpoints/NTbr1_last.pt`) thành một Private Dataset trên Kaggle (hoặc cập nhật phiên bản mới cho dataset code/checkpoint).
  2. Gắn dataset đó vào Kaggle Notebook và chạy — notebook tự quét `/kaggle/working/checkpoints` và `/kaggle/input/**`, chọn `NTbr1_last.pt` có `epoch` lớn nhất và đối chiếu `subset_sha256` trước khi tiếp tục.

---

## 5. Kiểm tra model bằng C++20 CLI tại máy cục bộ

Sau khi tải `NTbr1.onnx` và `NTbr1_meta.json` về máy cục bộ:

```powershell
build\cpp_runtime\b2_detect_cli.exe --model NTbr1.onnx --meta NTbr1_meta.json --source webcam --input 0
```

> **Lưu ý quan trọng về bản dựng C++ cục bộ:** File `build\cpp_runtime\b2_detect_cli.exe` hiện được biên dịch không có OpenCV (`OpenCV_DIR-NOTFOUND`), vì vậy:
> - `--source image --input <tep_hoac_thu_muc>` (hoặc `--source webcam --input <thu_muc_anh>`) chạy trực tiếp ngay với ảnh `.bmp` / `.ppm`.
> - Chế độ camera trực tiếp `--source webcam --input 0` (hoặc video `.mp4`/`.avi`) yêu cầu biên dịch lại `cpp_runtime` có liên kết OpenCV C++ SDK.
