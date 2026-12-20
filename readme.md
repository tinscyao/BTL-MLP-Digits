# Nhận dạng chữ số viết tay bằng MLP

Dự án học tập xây dựng mô hình nhận dạng chữ số viết tay từ 0 đến 9 bằng **Multilayer Perceptron (MLP)**, đồng thời cung cấp dashboard Flask để xem kết quả thí nghiệm, so sánh mô hình và thử dự đoán ảnh.

> Ứng dụng sử dụng các mô hình và báo cáo đã lưu trong thư mục [artifacts](artifacts/). Khởi chạy web app không huấn luyện lại mô hình.

## Nội dung

- [Tính năng](#tính-năng)
- [Công nghệ sử dụng](#công-nghệ-sử-dụng)
- [Kết quả](#kết-quả)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Cài đặt và chạy ứng dụng](#cài-đặt-và-chạy-ứng-dụng)
- [Chạy notebook](#chạy-notebook)
- [API](#api)
- [Lưu ý](#lưu-ý)

## Tính năng

- Dashboard tổng quan dữ liệu, kết quả và các thí nghiệm.
- So sánh MLP với Logistic Regression; xem confusion matrix và classification report.
- Khảo sát ảnh dự đoán sai trên tập test.
- Tải lên ảnh PNG/JPG/JPEG để nhận dạng chữ số.
- Trực quan hóa quá trình dự đoán: tiền xử lý ảnh, xác suất 10 lớp, logits và activation của tầng ẩn.
- Notebook thực hiện khám phá dữ liệu, huấn luyện, đánh giá và lưu các artifacts phục vụ ứng dụng.

## Công nghệ sử dụng

- Python, Flask
- PyTorch, scikit-learn, NumPy, Pillow, joblib
- HTML, CSS và JavaScript thuần
- Jupyter Notebook, pandas, matplotlib và seaborn cho phân tích/thí nghiệm

## Dữ liệu và mô hình

Dự án sử dụng bộ dữ liệu `sklearn.datasets.load_digits`, gồm 1.797 ảnh grayscale kích thước 8×8, tương ứng 64 đầu vào và 10 lớp chữ số. Dữ liệu được chia stratified thành 1.077 mẫu train, 360 mẫu validation và 360 mẫu test; các đặc trưng được chuẩn hóa từ khoảng pixel 0–16 về khoảng 0–1 khi huấn luyện.

MLP được lưu có kiến trúc **64 → 128 → 10**, dùng ReLU ở tầng ẩn và SGD. Mô hình đối chiếu là Logistic Regression.

## Kết quả

Kết quả test được ghi trong artifacts hiện có của dự án:

| Mô hình | Accuracy | Macro-F1 |
|---|---:|---:|
| MLP | 96,11% | 0,9608 |
| Logistic Regression | 95,56% | 0,9546 |

Đây là kết quả trên lần chia tập test hiện tại của `load_digits`, không phải cam kết hiệu năng trên mọi ảnh chữ viết tay. Các bảng khảo sát số neuron và learning rate được lưu trong thư mục [artifacts](artifacts/); kết quả validation trong các thí nghiệm này không nên nhầm với kết quả test ở bảng trên.

## Cấu trúc dự án

```text
.
├── app.py                                  # Flask app và API nhận dạng
├── BTL_MLP_Handwritten_Digit_Recognition.ipynb  # Phân tích, huấn luyện, đánh giá
├── requirements.txt                        # Các thư viện Python nền tảng
├── artifacts/                              # Model, báo cáo và kết quả thí nghiệm
│   ├── mlp_model.pth
│   ├── logistic_model.joblib
│   ├── summary.json
│   ├── classification_reports.json
│   ├── confusion_matrix_*.csv
│   └── *_experiments.csv, *_analysis.csv, final_results.csv
├── static/
│   ├── css/                                # style.css, dashboard.css
│   ├── js/                                 # dashboard.js, dashboard-data.js
│   └── report/
└── templates/
    ├── index.html                          # Dashboard ứng dụng
    └── dashboard.html
```

Một số artifacts cần thiết: `mlp_model.pth`, `logistic_model.joblib`, `summary.json`, `classification_reports.json` và hai tệp confusion matrix. Giữ nguyên thư mục `artifacts/` khi chạy ứng dụng.

`templates/dashboard.html` và `static/css/dashboard.css` cũng có trong repository, nhưng route hiện tại của Flask render `templates/index.html`.

## Cài đặt và chạy ứng dụng

### Yêu cầu

- Python 3.10 trở lên (khuyến nghị; chọn phiên bản tương thích với PyTorch trên máy).
- Git nếu muốn clone repository.

### 1. Tải mã nguồn

```bash
git clone <URL-repository>
cd BTL_MLP_Digits
```

Thay `<URL-repository>` bằng URL repository GitHub sau khi bạn tạo repository.

### 2. Tạo môi trường ảo

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn kích hoạt môi trường, có thể cho phép script trong phiên hiện tại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Cài thư viện

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch Pillow
```

`requirements.txt` hiện chứa các thư viện phân tích dữ liệu và Flask nhưng chưa khai báo PyTorch hoặc Pillow; hai thư viện này cần thiết để chạy `app.py`. Nếu cần CUDA/GPU, hãy chọn lệnh cài PyTorch phù hợp với hệ điều hành và phiên bản CUDA từ [trang cài đặt chính thức của PyTorch](https://pytorch.org/get-started/locally/). CPU là đủ để chạy ứng dụng mẫu.

### 4. Khởi chạy

Từ thư mục gốc của dự án, chạy:

```bash
python app.py
```

Mở [http://127.0.0.1:5000](http://127.0.0.1:5000) trên trình duyệt. Ứng dụng hiện cấu hình chạy development trên máy cục bộ với Flask debug mode.

## Chạy notebook

Mở [BTL_MLP_Handwritten_Digit_Recognition.ipynb](BTL_MLP_Handwritten_Digit_Recognition.ipynb) bằng Jupyter hoặc VS Code Notebook, chọn kernel từ môi trường Python đã tạo, sau đó chạy các cell theo thứ tự. Notebook cần các dependencies trong `requirements.txt`, cùng PyTorch và seaborn; có thể cài bổ sung bằng:

```bash
pip install torch seaborn jupyter
```

Một số cell xuất kết quả được viết cho Google Colab. Khi chạy ngoài Colab, có thể cần sửa phần lưu/tải artifacts theo đường dẫn trên máy. Notebook dùng bộ dữ liệu `load_digits` của scikit-learn nên không cần tải riêng tập dữ liệu.

## API

- `GET /` — hiển thị dashboard.
- `GET /recognition` — hiển thị cùng dashboard nhận dạng.
- `GET /api/misclassified` — trả về thống kê và ví dụ dự đoán sai từ tập test đã lưu.
- `POST /api/predict` — nhận ảnh và trả về dự đoán cùng dữ liệu trực quan hóa.

Với `/api/predict`, gửi `multipart/form-data` có trường `image`. Định dạng được chấp nhận: PNG, JPG hoặc JPEG; dung lượng tối đa 10 MB.

## Lưu ý

- Ảnh tải lên được chuyển grayscale, crop vùng nét, căn giữa, resize về 8×8 và chuẩn hóa trước khi đưa vào mô hình. Tiền xử lý này được thiết kế để tương thích với dữ liệu 8×8 của `load_digits`; kết quả có thể giảm với ảnh chụp, nền phức tạp hoặc chữ số không rõ.
- Ứng dụng cần artifacts có sẵn; nếu thiếu model hoặc báo cáo, một số trang/API sẽ không hoạt động.
- Flask debug mode chỉ dành cho phát triển cục bộ. Không dùng cấu hình hiện tại như một máy chủ production công khai.
