from flask import Flask, jsonify, render_template, request
from pathlib import Path
import base64
from io import BytesIO
import json
import pickle
import threading
import time
import csv

import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from scipy import ndimage as nd
from skimage.morphology import skeletonize
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

app = Flask(__name__)

ARTIFACTS_DIR = Path(app.root_path) / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "mlp_model.pth"
LOGISTIC_MODEL_PATH = ARTIFACTS_DIR / "logistic_model.joblib"
MAX_UPLOAD_SIZE = 10 * 1024 * 1024


class DigitMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


runtime_cache = {
    "mlp_model": None,
    "logistic_model": None,
    "mlp_random_state": None,
    "misclassified": None
}
misclassified_cache_lock = threading.Lock()


def get_mlp_model() -> DigitMLP:
    if runtime_cache["mlp_model"] is None:
        model = DigitMLP()
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        runtime_cache["mlp_model"] = model
        runtime_cache["mlp_random_state"] = checkpoint.get("random_state")
    return runtime_cache["mlp_model"]


def get_logistic_model():
    if runtime_cache["logistic_model"] is None:
        runtime_cache["logistic_model"] = joblib.load(LOGISTIC_MODEL_PATH)
    return runtime_cache["logistic_model"]


def _saved_confusion_matrix(filename):
    with open(ARTIFACTS_DIR / filename, "r", encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    return np.asarray([[int(value) for value in row] for row in rows[1:]], dtype=np.int64)


def _encode_test_image(image):
    # load_digits pixels are already grayscale values in the range 0–16.
    grayscale = np.clip(image * 255 / 16, 0, 255).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(grayscale).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _encode_preprocessing_image(image):
    """Encode a real preprocessing stage, using a thumbnail only for display."""
    preview = image.copy()
    preview.thumbnail((512, 512), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    preview.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _build_misclassified_data():
    model = get_mlp_model()
    random_state = runtime_cache["mlp_random_state"]
    if random_state is None:
        raise ValueError("Checkpoint MLP không lưu random_state để khôi phục tập Test.")

    summary = load_summary()
    digits = load_digits()
    targets = digits.target.astype(np.int64)
    all_indices = np.arange(targets.size)

    # Reproduced split: test_size=0.2, stratified, and the checkpoint's seed.
    # Both resulting confusion matrices are checked against the committed artifacts below.
    _, test_indices = train_test_split(
        all_indices,
        test_size=0.2,
        random_state=int(random_state),
        stratify=targets
    )
    expected_test_count = int(summary["split"]["test"])
    if len(test_indices) != expected_test_count:
        raise ValueError(
            f"Tập Test khôi phục có {len(test_indices)} mẫu, "
            f"summary.json yêu cầu {expected_test_count}."
        )

    # Both saved estimators were evaluated on load_digits features scaled to [0, 1].
    features = digits.data[test_indices].astype(np.float32) / 16.0
    true_labels = targets[test_indices]
    with torch.no_grad():
        test_tensor = torch.from_numpy(features)
        hidden_values = model.network[1](model.network[0](test_tensor))
        test_logits = model.network[2](hidden_values)
        mlp_probabilities = torch.softmax(test_logits, dim=1).cpu().numpy()
    mlp_predictions = mlp_probabilities.argmax(axis=1)

    logistic = get_logistic_model()
    logistic_predictions = logistic.predict(features).astype(np.int64)
    logistic_probabilities = logistic.predict_proba(features)

    mlp_matrix = np.zeros((10, 10), dtype=np.int64)
    logistic_matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(mlp_matrix, (true_labels, mlp_predictions), 1)
    np.add.at(logistic_matrix, (true_labels, logistic_predictions), 1)

    saved_mlp_matrix = _saved_confusion_matrix("confusion_matrix_mlp.csv")
    saved_logistic_matrix = _saved_confusion_matrix("confusion_matrix_logistic.csv")
    if not np.array_equal(mlp_matrix, saved_mlp_matrix):
        raise ValueError("Dự đoán MLP trên split khôi phục không khớp confusion_matrix_mlp.csv.")
    if not np.array_equal(logistic_matrix, saved_logistic_matrix):
        raise ValueError(
            "Dự đoán Logistic Regression trên split khôi phục "
            "không khớp confusion_matrix_logistic.csv."
        )

    expected_mlp_accuracy = float(summary["mlp"]["test_accuracy"])
    expected_logistic_accuracy = float(summary["logistic_regression"]["test_accuracy"])
    if not np.isclose(np.mean(mlp_predictions == true_labels), expected_mlp_accuracy):
        raise ValueError("Accuracy MLP trên split khôi phục không khớp summary.json.")
    if not np.isclose(np.mean(logistic_predictions == true_labels), expected_logistic_accuracy):
        raise ValueError("Accuracy Logistic Regression trên split khôi phục không khớp summary.json.")

    mlp_correct = mlp_predictions == true_labels
    logistic_correct = logistic_predictions == true_labels
    examples = []
    for position, dataset_index in enumerate(test_indices):
        if mlp_correct[position] and logistic_correct[position]:
            continue
        examples.append({
            "test_index": int(dataset_index),
            "test_position": position,
            "image": _encode_test_image(digits.images[dataset_index]),
            "true_label": int(true_labels[position]),
            "mlp_prediction": int(mlp_predictions[position]),
            "mlp_correct": bool(mlp_correct[position]),
            "mlp_confidence": float(mlp_probabilities[position, mlp_predictions[position]]),
            "logistic_prediction": int(logistic_predictions[position]),
            "logistic_correct": bool(logistic_correct[position]),
            "logistic_confidence": float(
                logistic_probabilities[position, logistic_predictions[position]]
            )
        })

    return {
        "stats": {
            "test_count": int(len(test_indices)),
            "mlp_wrong_count": int(np.count_nonzero(~mlp_correct)),
            "logistic_wrong_count": int(np.count_nonzero(~logistic_correct)),
            "both_wrong_count": int(np.count_nonzero(~mlp_correct & ~logistic_correct)),
            "misclassified_count": len(examples)
        },
        "examples": examples,
        "class_samples": [
            _encode_test_image(digits.images[targets == label].mean(axis=0))
            for label in range(10)
        ]
    }


def get_misclassified_data():
    if runtime_cache["misclassified"] is None:
        with misclassified_cache_lock:
            if runtime_cache["misclassified"] is None:
                runtime_cache["misclassified"] = _build_misclassified_data()
    return runtime_cache["misclassified"]




def binarize_digit(gray):
    """Ảnh xám (PIL) -> mặt nạ True/False của nét chữ, đã bỏ nền, khung, dòng kẻ, nhiễu."""
    g = gray.copy()
    g.thumbnail((400, 400), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.float32)
    if np.median(a) < 127:                      # nền tối -> đảo màu
        a = 255 - a
    if np.percentile(a, 60) > 235:              # nền trắng sạch: không cần khử nền
        background = np.full_like(a, 255)
    else:                                       # ảnh chụp giấy: ước lượng nền
        k = max(15, max(a.shape) // 6) | 1
        background = nd.uniform_filter(
            nd.grey_closing(a, size=(k // 2, k // 2)), k
        )
    ink = np.clip(background - nd.gaussian_filter(a, 0.8), 0, 255)   # khử bóng, nếp giấy

    # Ngưỡng Otsu
    hist = np.bincount(ink.astype(np.uint8).ravel(), minlength=256).astype(float)
    w = hist.cumsum(); m = (hist * np.arange(256)).cumsum()
    between = (m[-1] * w - m * w[-1]) ** 2 / (w * (w[-1] - w) + 1e-9)
    mask = ink > max(20, int(between.argmax()))

    labels, n = nd.label(mask, structure=np.ones((3, 3)))
    h, width = mask.shape
    scores = {}
    for i, (ys, xs) in enumerate(nd.find_objects(labels), start=1):
        ch, cw = ys.stop - ys.start, xs.stop - xs.start
        thin_line = (cw > 0.6 * width and ch < 0.08 * h) or (ch > 0.6 * h and cw < 0.08 * width)
        frame = cw > 0.9 * width or ch > 0.9 * h
        edge = ys.start <= 1 or xs.start <= 1 or ys.stop >= h - 1 or xs.stop >= width - 1
        if not (thin_line or (frame and edge)):
            part = labels[ys, xs] == i
            scores[i] = ink[ys, xs][part].sum() * (0.2 if edge else 1.0)
    if not scores:
        raise ValueError("Không tìm thấy nét chữ số trong ảnh.")
    best = max(scores.values())
    return np.isin(labels, [i for i, s in scores.items() if s >= 0.12 * best])


def to_load_digits(mask, stroke_target):
    """Mô phỏng load_digits: bitmap 32x32 -> đếm điểm mực trong từng ô 4x4 (0..16)."""
    ys, xs = np.where(mask)
    crop = Image.fromarray((mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8))
    scale = 32 / max(crop.size)
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    canvas = Image.new("L", (32, 32), 0)
    canvas.paste(crop.resize(size, Image.Resampling.BOX), ((32 - size[0]) // 2, (32 - size[1]) // 2))
    bitmap = np.asarray(canvas) > 64
    for _ in range(3):                           # làm đậm nét mảnh
        if 4 * nd.distance_transform_edt(bitmap)[bitmap].mean() - 2 >= stroke_target:
            break
        bitmap = nd.binary_dilation(bitmap)
    counts = bitmap.reshape(8, 4, 8, 4).sum(axis=(1, 3)).astype(np.float32)
    return bitmap, counts


def gray_features(image, include_trace=False):
    """
    Tiền xử lý ảnh chữ số cho MLP huấn luyện bằng sklearn load_digits.

    Output:
        features: numpy array (1, 64), giá trị [0, 16]
        trace: danh sách ảnh trung gian nếu include_trace=True
    """

    import numpy as np
    from PIL import Image, ImageOps

    # ==========================================
    # BƯỚC 1: ĐỌC ẢNH VÀ CHUYỂN GRAYSCALE
    # ==========================================

    image = ImageOps.exif_transpose(image).convert("L")
    pixels = np.asarray(image, dtype=np.float32)

    if pixels.size == 0:
        raise ValueError("Ảnh rỗng hoặc không hợp lệ.")

    trace = []

    def record_stage(name, label, stage_image):
        if include_trace:
            trace.append({
                "name": name,
                "label": label,
                "width": int(stage_image.width),
                "height": int(stage_image.height),
                "image": _encode_preprocessing_image(stage_image)
            })

    record_stage("grayscale", "Ảnh xám ban đầu", image)

    # ==========================================
    # BƯỚC 2: XÁC ĐỊNH NỀN VÀ ĐẢO MÀU
    # ==========================================

    corner_pixels = np.array([
        pixels[0, 0],
        pixels[0, -1],
        pixels[-1, 0],
        pixels[-1, -1]
    ])

    background_value = float(np.median(corner_pixels))
    background_is_white = background_value > 127

    # Chuẩn hóa quy ước:
    # Nền đen = 0, nét chữ sáng = 255
    if background_is_white:
        ink_image = 255.0 - pixels
    else:
        ink_image = pixels.copy()

    # ==========================================
    # BƯỚC 3: TẠO MASK NÉT CHỮ
    # ==========================================

    threshold = max(
        16.0,
        float(np.percentile(ink_image, 90)) * 0.15
    )

    ink_mask = ink_image > threshold

    # Loại nhiễu rất nhỏ bằng cách tìm vùng nét chính.
    ys, xs = np.where(ink_mask)

    if xs.size == 0:
        raise ValueError("Không tìm thấy nét chữ số trong ảnh.")

    # ==========================================
    # BƯỚC 4: TÌM BOUNDING BOX
    # ==========================================

    left = int(xs.min())
    right = int(xs.max())
    top = int(ys.min())
    bottom = int(ys.max())

    # Thêm padding quanh nét chữ.
    crop_padding = max(
        2,
        round(max(right - left + 1, bottom - top + 1) * 0.04)
    )

    left = max(0, left - crop_padding)
    right = min(image.width - 1, right + crop_padding)
    top = max(0, top - crop_padding)
    bottom = min(image.height - 1, bottom + crop_padding)

    cropped = Image.fromarray(
        np.clip(ink_image, 0, 255).astype(np.uint8)
    ).crop((left, top, right + 1, bottom + 1))

    record_stage(
        "cropped",
        "Vùng chữ số sau khi crop",
        cropped
    )

    # ==========================================
    # BƯỚC 5: GIỮ TỶ LỆ VÀ ĐƯA VÀO CANVAS VUÔNG
    # ==========================================

    width, height = cropped.size
    side = max(width, height)

    # Dành khoảng 80% canvas cho chữ số.
    target_side = 32
    scale = target_side / side

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    resized = cropped.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    canvas_size = 32

    canvas = Image.new(
        "L",
        (canvas_size, canvas_size),
        0
    )

    x_offset = (canvas_size - new_width) // 2
    y_offset = (canvas_size - new_height) // 2

    canvas.paste(resized, (x_offset, y_offset))

    record_stage(
        "centered",
        "Chữ số giữ tỷ lệ và căn giữa",
        canvas
    )

    # ==========================================
    # BƯỚC 6: RESIZE VỀ 8x8
    # ==========================================

    final_image = canvas.resize(
        (8, 8),
        Image.Resampling.LANCZOS
    )

    record_stage(
        "resized",
        "Ảnh sau resize 8x8",
        final_image
    )

    # ==========================================
    # BƯỚC 7: CHUẨN HÓA PIXEL [0, 16]
    # ==========================================

    final_pixels = np.asarray(
        final_image,
        dtype=np.float32
    )

    normalized = np.clip(
        final_pixels / 255.0 * 16.0,
        0,
        16
    )

    processed_image = Image.fromarray(
        np.rint(normalized / 16.0 * 255.0).astype(np.uint8)
    )

    record_stage(
        "processed",
        "Ảnh sau chuẩn hóa",
        processed_image
    )

    # ==========================================
    # BƯỚC 8: FLATTEN THÀNH 64 ĐẶC TRƯNG
    # ==========================================

    features = normalized.reshape(1, 64).astype(np.float32)

    print("========== PREPROCESSING ==========")
    print("Ảnh ban đầu:", image.size)
    print("Nền trắng:", background_is_white)
    print("Bounding box:", left, top, right, bottom)
    print("Kích thước cuối:", final_image.size)
    print("Input shape:", features.shape)
    print("Pixel min:", float(features.min()))
    print("Pixel max:", float(features.max()))
    print("Ma trận 8x8:")
    print(features.reshape(8, 8))

    if include_trace:
        return features, trace

    return features


def is_block_image(image):
    """True nếu ảnh đã là lưới 8x8 của load_digits (kể cả đã phóng to)."""
    gray = image.convert("L")
    blocks = gray.resize((8, 8), Image.Resampling.BOX).resize(gray.size, Image.Resampling.NEAREST)
    diff = np.abs(np.asarray(gray, float) - np.asarray(blocks, float))
    # Đếm số pixel lệch: ảnh nét mảnh có sai số trung bình nhỏ nhưng không phải ảnh ô vuông.
    return (diff > 30).mean() < 0.001


def to_digit_features(mask, width=3):
    """Cắt chữ số, đưa mọi nét về cùng độ dày rồi đếm thành lưới 8x8 (0..16).

    """
    ys, xs = np.where(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, wide = crop.shape
    target = 128 - width * 4
    scale = target / max(height, wide)
    new_h, new_w = max(1, round(height * scale)), max(1, round(wide * scale))
    resized = Image.fromarray((crop * 255).astype(np.uint8)).resize((new_w, new_h), Image.Resampling.BILINEAR)
    skeleton = skeletonize(np.pad(np.asarray(resized) > 90, 2))[2:-2, 2:-2]
    canvas = np.zeros((128, 128), bool)
    top, left = (128 - new_h) // 2, (128 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = skeleton
    bitmap = nd.distance_transform_edt(~canvas) <= width * 2
    counts = bitmap.reshape(8, 16, 8, 16).mean(axis=(1, 3)) * 16
    return bitmap, counts.astype(np.float32)


def preprocess_digit_image(image, include_trace=False):
    """Ảnh bất kỳ -> 64 đặc trưng [0, 16] theo cách tạo của load_digits."""
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
    image = image.convert("L")

    # Ảnh đã ở dạng 8x8 của load_digits (kể cả đã phóng to): dùng trực tiếp.
    if is_block_image(image):
        small = image.resize((8, 8), Image.Resampling.BOX)
        counts = np.asarray(small, dtype=np.float32)
        if np.median(counts[:, [0, -1]]) > 127:     # nền trắng -> đảo màu
            counts = 255 - counts
        counts = counts * 16 / 255
        mask = np.asarray(image) < 128 if np.median(image) > 127 else np.asarray(image) > 127
        bitmap = np.asarray(image.resize((32, 32)))
        bitmap = 255 - bitmap if np.median(bitmap) > 127 else bitmap
        bitmap = bitmap > 127
    else:
        # Lấy trung bình 4 cách tiền xử lý để bớt phụ thuộc vào độ đậm của nét.
        mask = binarize_digit(image)
        bitmap, thick = to_load_digits(mask, stroke_target=5)
        variants = [thick, to_digit_features(mask, 3)[1], to_digit_features(mask, 4)[1]]
        try:
            variants.append(gray_features(image).reshape(8, 8))
        except ValueError:
            pass
        counts = np.mean(variants, axis=0).astype(np.float32)

    features = counts.reshape(1, 64)

    print("Ma trận 8x8 đưa vào mô hình:")
    print(counts.astype(int))

    if not include_trace:
        return features

    def as_image(array):
        return Image.fromarray(array.astype(np.uint8))

    stages = [
        ("grayscale", "Ảnh xám ban đầu", image),
        ("cropped", "Nét chữ sau khi bỏ nền", as_image(mask * 255)),
        ("centered", "Nét chữ sau khi làm đậm", as_image(bitmap * 255)),
        ("resized", "Trung bình các cách tiền xử lý (8x8)", as_image(counts * 255 / 16)),
        ("processed", "Ảnh đưa vào mô hình", as_image(counts * 255 / 16)),
    ]
    trace = [{
        "name": name,
        "label": label,
        "width": int(stage.width),
        "height": int(stage.height),
        "image": _encode_preprocessing_image(stage)
    } for name, label, stage in stages]
    return features, trace


def load_summary():
    summary_path = ARTIFACTS_DIR / "summary.json"

    with open(summary_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_analysis_data():
    def load_csv(name):
        path = ARTIFACTS_DIR / name
        with open(path, "r", encoding="utf-8", newline="") as file:
            return list(csv.reader(file))

    with open(ARTIFACTS_DIR / "classification_reports.json", "r", encoding="utf-8") as file:
        classification_reports = json.load(file)

    return {
        "confusion_mlp": load_csv("confusion_matrix_mlp.csv"),
        "confusion_logistic": load_csv("confusion_matrix_logistic.csv"),
        "classification_reports": classification_reports
    }


@app.route("/")
def dashboard():
    summary = load_summary()
    analysis = load_analysis_data()

    mlp = summary["mlp"]
    logistic = summary["logistic_regression"]

    return render_template(
        "index.html",
        summary=summary,
        mlp=mlp,
        logistic=logistic,
        analysis=analysis,
        mlp_accuracy=mlp["test_accuracy"] * 100,
        logistic_accuracy=logistic["test_accuracy"] * 100,
        mlp_f1=mlp["test_macro_f1"],
        logistic_f1=logistic["test_macro_f1"]
    )


@app.route("/recognition")
def index():
    summary = load_summary()
    analysis = load_analysis_data()
    mlp = summary["mlp"]
    logistic = summary["logistic_regression"]
    return render_template(
        "index.html",
        summary=summary,
        mlp=mlp,
        logistic=logistic,
        analysis=analysis,
        mlp_accuracy=mlp["test_accuracy"] * 100,
        logistic_accuracy=logistic["test_accuracy"] * 100,
        mlp_f1=mlp["test_macro_f1"],
        logistic_f1=logistic["test_macro_f1"]
    )


@app.route("/api/misclassified")
def misclassified_images():
    try:
        return jsonify(get_misclassified_data())
    except FileNotFoundError as exc:
        return jsonify({"error": f"Thiếu artifact cần thiết: {exc.filename or exc}"}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409
    except (OSError, RuntimeError, ImportError, AttributeError, KeyError,
            EOFError, pickle.UnpicklingError) as exc:
        app.logger.exception("Không thể tạo danh sách ảnh dự đoán sai")
        return jsonify({"error": f"Không thể tải dữ liệu dự đoán sai: {exc}"}), 500


@app.route("/api/predict", methods=["POST"])
def predict_digit():
    started = time.perf_counter()

    if "image" not in request.files:
        return jsonify({"error": "Vui lòng chọn ảnh trước khi dự đoán."}), 400

    uploaded = request.files["image"]
    if not uploaded.filename:
        return jsonify({"error": "Vui lòng chọn ảnh trước khi dự đoán."}), 400

    allowed_extensions = {"png", "jpg", "jpeg"}
    extension = uploaded.filename.rsplit(".", 1)[-1].lower() if "." in uploaded.filename else ""
    if extension not in allowed_extensions:
        return jsonify({"error": "Định dạng không được hỗ trợ. Chỉ chấp nhận PNG, JPG hoặc JPEG."}), 400

    try:
        uploaded.stream.seek(0, 2)
        size = uploaded.stream.tell()
        uploaded.stream.seek(0)
        if size > MAX_UPLOAD_SIZE:
            return jsonify({"error": "Ảnh vượt quá dung lượng cho phép 10 MB."}), 400

        image = Image.open(uploaded.stream)
        image.load()
        original_size = {"width": int(image.width), "height": int(image.height)}
        original_format = image.format or extension.upper()
        original_filename = Path(uploaded.filename).name
        features, preprocessing_steps = preprocess_digit_image(image, include_trace=True)
        tensor = torch.from_numpy(features / 16.0).float()

        model = get_mlp_model()
        with torch.no_grad():
            # Keep layer order identical to forward(), with request-local values
            # and no hooks that could leak data across simultaneous requests.
            hidden_pre_activation = model.network[0](tensor)
            hidden_activation = model.network[1](hidden_pre_activation)
            logits = model.network[2](hidden_activation)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

        predicted = int(probabilities.argmax())
        probability = float(probabilities[predicted])
        processing_ms = round((time.perf_counter() - started) * 1000, 2)
        hidden_values = hidden_activation[0].cpu().numpy()
        logits_values = logits[0].cpu().numpy()
        input_values = features[0]
        hidden_layer = model.network[0]
        output_layer = model.network[2]

        return jsonify({
            "digit": predicted,
            "probability": probability,
            "probabilities": [float(value) for value in probabilities],
            "processing_ms": processing_ms,
            "source": {
                "filename": original_filename,
                "width": original_size["width"],
                "height": original_size["height"],
                "format": original_format
            },
            "preprocessing_steps": preprocessing_steps,
            "input_matrix": features.reshape(8, 8).tolist(),
            "input_vector": [float(value) for value in input_values],
            "hidden_pre_activation": [float(value) for value in hidden_pre_activation[0].cpu().numpy()],
            "hidden_activation": [float(value) for value in hidden_values],
            "hidden_weights": hidden_layer.weight.detach().cpu().tolist(),
            "hidden_bias": hidden_layer.bias.detach().cpu().tolist(),
            "logits": [float(value) for value in logits_values],
            "output_weights": output_layer.weight.detach().cpu().tolist(),
            "output_bias": output_layer.bias.detach().cpu().tolist()
        })
    except FileNotFoundError:
        return jsonify({"error": "Không tìm thấy mô hình đã lưu tại artifacts/mlp_model.pth."}), 500
    except (OSError, ValueError) as exc:
        return jsonify({"error": f"Ảnh không hợp lệ: {exc}"}), 400
    except (RuntimeError, ImportError, AttributeError, KeyError,
            EOFError, pickle.UnpicklingError) as exc:
        return jsonify({"error": f"Lỗi dự đoán: {exc}"}), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )