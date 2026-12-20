# DIGIT MLP --- Nhận dạng chữ số viết tay bằng mạng nơ-ron đa lớp

> **Bài tập lớn môn Học máy (Machine Learning)**\
> Xây dựng ứng dụng web nhận dạng chữ số viết tay từ ảnh bằng
> **Multilayer Perceptron (MLP)** và so sánh với **Logistic
> Regression**.

## 1. Giới thiệu

DIGIT MLP là ứng dụng web minh họa quy trình xây dựng và sử dụng mô hình
học máy để phân loại chữ số viết tay từ `0` đến `9`.

Dự án sử dụng bộ dữ liệu `Digits` của Scikit-learn
(`sklearn.datasets.load_digits`), gồm 1.797 ảnh grayscale kích thước 8 ×
8 pixel. Mỗi ảnh được biểu diễn bằng 64 đặc trưng đầu vào.

Ứng dụng không chỉ thực hiện dự đoán mà còn cung cấp dashboard để quan
sát dữ liệu, cấu hình mô hình, kết quả đánh giá và các bước suy luận của
MLP.

### Mục tiêu

-   Tìm hiểu quy trình xây dựng mô hình phân loại ảnh.
-   Thực hành tiền xử lý dữ liệu và biểu diễn ảnh thành vector đặc
    trưng.
-   Xây dựng mạng nơ-ron đa lớp bằng PyTorch.
-   So sánh MLP với Logistic Regression.
-   Đánh giá bằng Accuracy, Precision, Recall, F1-score và Confusion
    Matrix.
-   Trực quan hóa quá trình inference để giải thích cách mô hình đưa ra
    dự đoán.

## 2. Công nghệ

  -----------------------------------------------------------------------
  Thành phần              Công nghệ               Vai trò
  ----------------------- ----------------------- -----------------------
  Ngôn ngữ                Python                  Xử lý dữ liệu, huấn
                                                  luyện và suy luận

  Backend                 Flask                   Máy chủ web và API

  Deep Learning           PyTorch                 Xây dựng, nạp và chạy
                                                  MLP

  Machine Learning        Scikit-learn            Dataset, Logistic
                                                  Regression và đánh giá

  Tính toán               NumPy                   Xử lý dữ liệu số

  Xử lý ảnh               Pillow                  Đọc và tiền xử lý ảnh

  Frontend                HTML, CSS, JavaScript   Giao diện dashboard

  Lưu mô hình             PyTorch, Joblib         Lưu và nạp mô hình đã
                                                  huấn luyện
  -----------------------------------------------------------------------

## 3. Bộ dữ liệu

Nguồn dữ liệu: `sklearn.datasets.load_digits`.

  Thuộc tính             Giá trị
  ---------------- -------------
  Tổng số mẫu              1.797
  Kích thước ảnh     8 × 8 pixel
  Số đặc trưng                64
  Số lớp               10 (0--9)
  Training                 1.077
  Validation                 360
  Test                       360

Ảnh là ảnh grayscale; giá trị pixel trong dataset nằm trong khoảng
0--16.

Tài liệu: - [Scikit-learn ---
load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) -
[UCI --- Optical Recognition of Handwritten
Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)

**Lưu ý:** Ảnh người dùng tải lên có thể khác dữ liệu huấn luyện về độ
dày nét, vị trí, kích thước và phong cách viết. Việc tiền xử lý và sự
khác biệt phân phối dữ liệu có thể ảnh hưởng đến kết quả.

## 4. Kiến trúc mô hình

### 4.1. Multilayer Perceptron

``` text
Input Layer          Hidden Layer          Output Layer
  64 features  ───►   128 neurons   ───►    10 classes
                         ReLU
```

  Thành phần      Cấu hình
  --------------- --------------
  Input           64 đặc trưng
  Hidden layer    128 neuron
  Activation      ReLU
  Output          10 neuron
  Optimizer       SGD
  Learning rate   0.1
  Batch size      32
  Best epoch      96

Phép biến đổi tại lớp tuyến tính:

\[ z = Wx + b \]

Hàm kích hoạt ReLU:

\[ a = `\operatorname{ReLU}`{=tex}(z) = `\max`{=tex}(0,z) \]

Softmax chuyển logits thành phân phối xác suất:

\[ P(y=i)=`\frac{e^{z_i}}{\sum_{j=0}^{9}e^{z_j}}`{=tex} \]

Lớp dự đoán:

\[ `\hat{y}`{=tex}=`\operatorname{argmax}`{=tex}\_{i}P(y=i) \]

### 4.2. Logistic Regression

Logistic Regression được dùng làm mô hình đối chứng để so sánh hiệu quả
phân loại với MLP.

## 5. Kết quả đánh giá

Theo `artifacts/summary.json`, kết quả test được lưu như sau:

  Chỉ số                   MLP   Logistic Regression
  --------------- ------------ ---------------------
  Test Accuracy     **96,11%**                95,56%
  Macro-F1          **0,9608**                0,9546

Trong lần thực nghiệm được lưu, MLP có Accuracy và Macro-F1 cao hơn
Logistic Regression.

-   **Accuracy:** Tỷ lệ dự đoán đúng trên tổng số mẫu.
-   **Precision:** Tỷ lệ dự đoán đúng trong số mẫu được dự đoán thuộc
    một lớp.
-   **Recall:** Tỷ lệ mẫu của một lớp được nhận diện đúng.
-   **F1-score:** Trung bình điều hòa giữa Precision và Recall.
-   **Confusion Matrix:** Ma trận thể hiện số lượng mẫu theo nhãn thật
    và nhãn dự đoán.

Kết quả có thể thay đổi khi huấn luyện lại, tùy cách chia dữ liệu,
random seed và cấu hình thực nghiệm.

## 6. Chức năng ứng dụng

### Tổng quan (Overview)

-   Giới thiệu đề tài và bộ dữ liệu.
-   Hiển thị chỉ số tổng quan.
-   Trình bày kiến trúc MLP.
-   So sánh Accuracy của MLP và Logistic Regression.
-   Hiển thị phân chia dữ liệu.

### Dữ liệu (Dataset)

Khu vực quan sát và tìm hiểu bộ dữ liệu chữ số viết tay theo nội dung
được triển khai trong dashboard.

### Khảo sát Neuron

Trình bày các phân tích và thí nghiệm liên quan đến neuron dựa trên dữ
liệu thực nghiệm đã lưu.

### Learning Rate

Hiển thị kết quả thí nghiệm với các giá trị learning rate khác nhau.

### So sánh mô hình

So sánh MLP và Logistic Regression dựa trên các chỉ số đánh giá.

### Confusion Matrix

-   Hiển thị ma trận nhầm lẫn.
-   Phân tích các cặp chữ số dễ bị nhầm.
-   Trình bày Precision, Recall và F1-score theo lớp.
-   Có thể hiển thị ảnh dự đoán sai nếu có dữ liệu test index và ảnh
    tương ứng được khôi phục chính xác.

### Nhận dạng chữ số (Recognition)

-   Tải ảnh PNG, JPG hoặc JPEG.
-   Tiền xử lý ảnh.
-   Dự đoán bằng mô hình MLP đã lưu.
-   Hiển thị chữ số dự đoán, xác suất các lớp và thời gian xử lý.
-   Trực quan hóa các bước inference: ảnh đầu vào, preprocessing, vector
    đặc trưng, hidden layer, output layer và kết quả cuối cùng.

### Thông tin mô hình

Cung cấp thông tin về kiến trúc và cấu hình mô hình.

## 7. Cấu trúc thư mục

Cấu trúc tham khảo theo các file hiện có trong dự án; tên hoặc vị trí
file có thể khác tùy phiên bản workspace.

``` text
BTL_MLP_Digits/
│
├── app.py
├── templates/
│   └── index.html
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       ├── dashboard-data.js
│       └── dashboard.js
├── artifacts/
│   ├── mlp_model.pth
│   ├── logistic_model.joblib
│   ├── summary.json
│   ├── classification_reports.json
│   ├── confusion_matrix_mlp.csv
│   ├── confusion_matrix_logistic.csv
│   ├── learning_rate_experiments.csv
│   ├── neuron_analysis.csv
│   └── neuron_experiments.csv
├── README.md
└── requirements.txt
```

  File                            Vai trò
  ------------------------------- ---------------------------------------------------------
  `app.py`                        Khởi tạo Flask, nạp MLP, tiền xử lý ảnh và cung cấp API
  `templates/index.html`          HTML template
  `static/css/style.css`          Giao diện
  `static/js/dashboard.js`        Điều hướng và render dashboard
  `static/js/dashboard-data.js`   Dữ liệu/phần hỗ trợ dashboard
  `mlp_model.pth`                 Checkpoint mô hình MLP
  `logistic_model.joblib`         Mô hình Logistic Regression
  `summary.json`                  Kết quả tổng hợp
  `classification_reports.json`   Báo cáo phân loại
  Các file CSV                    Confusion Matrix và dữ liệu thực nghiệm

Không xóa thư mục `artifacts/` khi chạy ứng dụng. Đây là các file cần
thiết để nạp mô hình và hiển thị kết quả đã lưu.

## 8. Cài đặt

### 8.1. Yêu cầu

-   Windows 10/11, Linux hoặc macOS.
-   Python 3.10 trở lên, tương thích với phiên bản PyTorch được cài.
-   Visual Studio Code (khuyến nghị).
-   Kết nối Internet khi cài thư viện.

### 8.2. Lấy mã nguồn

``` bash
git clone <REPOSITORY_URL>
cd BTL_MLP_Digits
```

Hoặc tải mã nguồn về máy, giải nén và mở thư mục dự án trong VS Code.

### 8.3. Tạo môi trường ảo

Windows PowerShell:

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn script trong phiên hiện tại:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

``` bash
source .venv/bin/activate
```

### 8.4. Cài thư viện

``` bash
python -m pip install --upgrade pip
python -m pip install flask numpy torch scikit-learn pillow joblib
```

Nếu repository có `requirements.txt` đã được cập nhật đầy đủ:

``` bash
python -m pip install -r requirements.txt
```

**PyTorch:** Nếu cần CUDA/GPU, hãy chọn lệnh cài đặt phù hợp với hệ điều
hành và phiên bản CUDA tại [trang cài đặt
PyTorch](https://pytorch.org/get-started/locally/). Bản CPU thường đủ
cho chức năng suy luận cơ bản.

### 8.5. Kiểm tra môi trường

``` bash
python -c "import flask, numpy, torch, sklearn, PIL, joblib; print('Environment OK')"
```

Nếu hiển thị `Environment OK`, các thư viện chính đã import thành công.

## 9. Chạy ứng dụng

Mở terminal tại thư mục gốc dự án, kích hoạt môi trường ảo rồi chạy:

``` bash
python app.py
```

Mở trình duyệt:

``` text
http://127.0.0.1:5000
```

Dừng server bằng `Ctrl + C`.

### Kiểm tra chức năng nhận dạng

1.  Mở trang **Nhận dạng chữ số**.
2.  Chọn ảnh PNG, JPG hoặc JPEG.
3.  Nhấn **Dự đoán**.
4.  Quan sát nhãn dự đoán, xác suất và thời gian xử lý.
5.  Mở **Xem quy trình nhận dạng** để theo dõi các bước inference nếu
    chức năng này có trong phiên bản đang chạy.

## 10. Quy trình inference tổng quát

``` text
Ảnh người dùng tải lên
          │
          ▼
        Đọc ảnh
          │
          ▼
   Chuyển sang Grayscale
          │
          ▼
  Xác định vùng chữ số
          │
          ▼
    Crop và căn giữa
          │
          ▼
       Resize 8×8
          │
          ▼
  Đảo màu / chuẩn hóa pixel
          │
          ▼
  Flatten thành vector 64
          │
          ▼
    Linear: 64 → 128
          │
          ▼
          ReLU
          │
          ▼
    Linear: 128 → 10
          │
          ▼
        Softmax
          │
          ▼
 Argmax — chọn lớp xác suất cao nhất
          │
          ▼
      Kết quả dự đoán
```

Sơ đồ mô tả pipeline tổng quát. Chi tiết tiền xử lý cần được đối chiếu
với implementation trong `app.py` và mã nguồn huấn luyện để bảo đảm đúng
với phiên bản đang sử dụng.

## 11. Lưu ý và giới hạn

1.  **Độ phân giải:** Mô hình được xây dựng với ảnh 8 × 8; khi resize
    ảnh thực tế, một số chi tiết có thể bị mất.
2.  **Phong cách chữ viết:** Mô hình có thể nhầm lẫn với kiểu viết khác
    các mẫu trong tập huấn luyện.
3.  **Softmax:** Xác suất đầu ra thể hiện mức độ ưu tiên tương đối giữa
    các lớp, không mặc nhiên là độ tin cậy đã được hiệu chuẩn.
4.  **Tiền xử lý:** Crop, căn giữa, đảo màu và chuẩn hóa ảnh ảnh hưởng
    trực tiếp đến dự đoán.
5.  **Tái lập:** Muốn tái lập chính xác kết quả cần có mã nguồn huấn
    luyện, random seed, cách chia dữ liệu, cấu hình và đúng artifacts.
6.  **Artifacts:** Không thay thế hoặc xóa checkpoint và file kết quả
    nếu chưa sao lưu.
7.  **Phiên bản thư viện:** Khác biệt phiên bản có thể ảnh hưởng đến
    việc nạp checkpoint hoặc tái lập thực nghiệm.

## 12. Hướng phát triển

-   Bổ sung dữ liệu huấn luyện đa dạng hơn.
-   Thử nghiệm augmentation phù hợp với chữ số viết tay.
-   Cải thiện pipeline tiền xử lý ảnh tải lên.
-   Phân tích các trường hợp dự đoán sai.
-   So sánh MLP với CNN.
-   Thử nghiệm optimizer, learning rate và kiến trúc khác.
-   Đánh giá khả năng tổng quát hóa trên dữ liệu ngoài tập huấn luyện.
-   Mở rộng trực quan hóa activation và trọng số của mạng.

## 13. Tài liệu tham khảo

-   [Scikit-learn ---
    load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
-   [Scikit-learn --- Model
    evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
-   [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
-   [Flask Documentation](https://flask.palletsprojects.com/)
-   [NumPy Documentation](https://numpy.org/doc/)
-   [Pillow Documentation](https://pillow.readthedocs.io/)

## 14. Thông tin dự án

-   **Tên dự án:** DIGIT MLP --- Handwritten Digit Recognition
-   **Học phần:** Học máy (Machine Learning)
-   **Chủ đề:** Phân loại chữ số viết tay bằng mạng nơ-ron đa lớp
-   **Phiên bản tài liệu:** 1.0

> Khi cập nhật mã nguồn, hãy đồng bộ lại hướng dẫn và danh sách file để
> README luôn phản ánh đúng phiên bản dự án.
