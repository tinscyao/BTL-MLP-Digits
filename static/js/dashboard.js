(() => {
    const summary = window.MLP_SUMMARY;
    const data = window.MLP_DATA;
    const content = document.getElementById("view-content");
    const sidebar = document.getElementById("sidebar");
    let misclassifiedData = null;
    let misclassifiedRequest = null;

    const labels = {
        overview: ["Tổng quan", "Model Overview", "Tổng quan dữ liệu, kiến trúc và hiệu suất mô hình MLP."],
        dataset: ["Dữ liệu", "Dataset", "Thông tin tập dữ liệu từ summary.json."],
        neurons: ["Khảo sát Neuron", "Neuron Experiments", "Validation Accuracy và Macro-F1 theo số neuron."],
        "learning-rate": ["Learning Rate", "Learning Rate Experiments", "Validation Accuracy và Macro-F1 theo learning rate."],
        comparison: ["So sánh mô hình", "Model Comparison", "So sánh MLP và Logistic Regression trên tập Test."],
        confusion: ["Confusion Matrix", "Confusion Matrix", "Ma trận nhầm lẫn được đọc từ các file CSV thực nghiệm."],
        recognition: ["Nhận dạng chữ số", "Digit Recognition", "Giao diện nhận dạng chữ số viết tay."],
        model: ["Thông tin mô hình", "Model Information", "Cấu trúc và cấu hình huấn luyện của MLP."]
    };

    function formatPercent(value) {
        return (value * 100).toFixed(2) + "%";
    }

    function comparisonResults() {
        return [
            {
                model: "MLP",
                accuracy: summary.mlp.test_accuracy,
                macroF1: summary.mlp.test_macro_f1
            },
            {
                model: "Logistic Regression",
                accuracy: summary.logistic_regression.test_accuracy,
                macroF1: summary.logistic_regression.test_macro_f1
            }
        ];
    }

    function setHeader(view) {
        const label = labels[view] || labels.overview;
        document.getElementById("breadcrumb-current").textContent = label[0];
        document.getElementById("page-title").textContent = label[1];
        document.getElementById("page-description").textContent = label[2];
        document.querySelectorAll("[data-view]").forEach((button) => {
            const active = button.dataset.view === view;
            button.classList.toggle("active", active);
            if (active) button.setAttribute("aria-current", "page");
            else button.removeAttribute("aria-current");
        });
    }

    function lineChart(rows, xKey, labelKey, title) {
        const width = 720;
        const height = 280;
        const left = 58;
        const right = 18;
        const top = 24;
        const bottom = 42;
        const plotWidth = width - left - right;
        const plotHeight = height - top - bottom;
        const accuracy = rows.map((row) => row.valAccuracy);
        const f1 = rows.map((row) => row.valMacroF1);
        const min = 0.7;
        const max = 1;
        const x = (index) => left + (rows.length === 1 ? plotWidth / 2 : index * plotWidth / (rows.length - 1));
        const y = (value) => top + (max - value) * plotHeight / (max - min);
        const path = (values) => values.map((value, index) => `${index ? "L" : "M"} ${x(index)} ${y(value)}`).join(" ");
        const ticks = [0.7, 0.8, 0.9, 1];

        return `
            <div class="chart-card card">
                <div class="card-header"><div><span class="section-kicker">${title}</span><h2>So sánh chỉ số validation</h2></div></div>
                <svg class="line-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="${title}">
                    ${ticks.map((tick) => `<line x1="${left}" y1="${y(tick)}" x2="${width-right}" y2="${y(tick)}" class="grid-line"/>
                        <text x="${left-10}" y="${y(tick)+4}" text-anchor="end" class="axis-text">${tick.toFixed(1)}</text>`).join("")}
                    ${rows.map((row, index) => `<text x="${x(index)}" y="${height-12}" text-anchor="middle" class="axis-text">${row[xKey]}</text>`).join("")}
                    <path d="${path(accuracy)}" class="chart-path accuracy"/>
                    <path d="${path(f1)}" class="chart-path f1"/>
                    ${accuracy.map((value, index) => `<circle cx="${x(index)}" cy="${y(value)}" r="5" class="point accuracy"/>`).join("")}
                    ${f1.map((value, index) => `<circle cx="${x(index)}" cy="${y(value)}" r="5" class="point f1"/>`).join("")}
                </svg>
                <div class="chart-legend"><span><i class="legend-blue"></i>Validation Accuracy</span><span><i class="legend-teal"></i>Validation Macro-F1</span></div>
            </div>`;
    }

    function overviewView() {
        const split = summary.split;
        const splitTotal = summary.total_samples;
        const splitRows = [
            { key: "train", label: "Training", count: split.train },
            { key: "validation", label: "Validation", count: split.validation },
            { key: "test", label: "Testing", count: split.test }
        ];
        splitRows.forEach((row) => {
            row.width = Number((row.count / splitTotal * 100).toFixed(4));
            row.percent = row.count / splitTotal * 100;
        });
        splitRows[2].width = 100 - splitRows[0].width - splitRows[1].width;

        content.innerHTML = `
            <section class="kpi-grid">
                <article class="kpi-card accent"><div class="kpi-head"><span>MLP Test Accuracy</span><span class="kpi-icon">MLP</span></div><strong>${formatPercent(summary.mlp.test_accuracy).replace("%","")}<small>%</small></strong><p>Tập Test — ${summary.split.test} mẫu</p></article>
                <article class="kpi-card"><div class="kpi-head"><span>MLP Macro-F1</span><span class="kpi-icon neutral">F1</span></div><strong>${summary.mlp.test_macro_f1.toFixed(4)}</strong><p>Trung bình 10 lớp</p></article>
                <article class="kpi-card"><div class="kpi-head"><span>Logistic Accuracy</span><span class="kpi-icon teal">LR</span></div><strong>${formatPercent(summary.logistic_regression.test_accuracy).replace("%","")}<small>%</small></strong><p>Mô hình so sánh</p></article>
                <article class="kpi-card"><div class="kpi-head"><span>Tổng số mẫu</span><span class="kpi-icon neutral">DS</span></div><strong>${summary.total_samples}</strong><p>${summary.dataset}</p></article>
            </section>
            <section class="content-grid">
                <article class="card project-card"><div class="card-header"><div><span class="section-kicker">Project</span><h2>Giới thiệu đề tài</h2></div></div><p class="lead">Xây dựng mạng nơ-ron đa lớp để nhận dạng chữ số viết tay.</p><dl class="data-list"><div><dt>Bộ dữ liệu</dt><dd>${summary.dataset}</dd></div><div><dt>Kích thước ảnh</dt><dd>${summary.image_size}</dd></div><div><dt>Đặc trưng đầu vào</dt><dd>${summary.input_features}</dd></div><div><dt>Số lớp</dt><dd>${summary.num_classes}</dd></div></dl></article>
                <article class="card architecture-card"><div class="card-header"><div><span class="section-kicker">Architecture</span><h2>Kiến trúc MLP</h2></div><span class="pill">Feed-forward</span></div><div class="architecture">${summary.mlp.architecture.map((value, index) => `<div class="layer"><strong>${value}</strong><span>${index === 0 ? "Input" : index === summary.mlp.architecture.length - 1 ? "Output" : "Hidden"}</span></div>${index < summary.mlp.architecture.length - 1 ? '<div class="arrow">→</div>' : ""}`).join("")}</div><div class="config-grid"><div><span>Activation</span><strong>${summary.mlp.activation}</strong></div><div><span>Optimizer</span><strong>${summary.mlp.optimizer}</strong></div><div><span>Learning rate</span><strong>${summary.mlp.learning_rate}</strong></div><div><span>Batch size</span><strong>${summary.mlp.batch_size}</strong></div><div><span>Best epoch</span><strong>${summary.mlp.best_epoch}</strong></div></div></article>
                <article class="card comparison-card"><div class="card-header"><div><span class="section-kicker">Test set</span><h2>So sánh mô hình</h2></div></div>${comparisonResults().map((row) => `<div class="comparison-row"><div class="model-line"><span><b>${row.model}</b> Test Accuracy</span><strong>${formatPercent(row.accuracy)}</strong></div><div class="progress-track"><div class="progress ${row.model === "MLP" ? "mlp" : "logistic"}" style="width:${row.accuracy * 100}%"></div></div></div>`).join("")}</article>
                <article class="card split-card">
                    <div class="card-header"><div><span class="section-kicker">Dataset</span><h2>Phân chia dữ liệu</h2></div></div>
                    <div class="split-total"><span>Tổng số mẫu</span><strong>${splitTotal.toLocaleString("vi-VN")}</strong></div>
                    <div class="split-bar" aria-hidden="true">${splitRows.map((row) => `<span class="split-segment ${row.key}" style="width:${row.width.toFixed(4)}%" title="${row.label}: ${row.count.toLocaleString("vi-VN")} mẫu (${row.percent.toFixed(1)}%)"></span>`).join("")}</div>
                    <div class="split-legend" role="list" aria-label="Chi tiết phân chia dữ liệu">
                        ${splitRows.map((row) => `<div class="split-legend-item" role="listitem"><span class="split-dot ${row.key}" aria-hidden="true"></span><span class="split-name">${row.label}</span><strong>${row.count.toLocaleString("vi-VN")} <small>${row.percent.toFixed(1)}%</small></strong></div>`).join("")}
                    </div>
                </article>
            </section>`;
    }

    function datasetView() {
        const splitTotal = summary.split.train + summary.split.validation + summary.split.test;
        const splitMatches = splitTotal === summary.total_samples;
        const splitRows = [
            { key: "train", label: "Training", count: summary.split.train },
            { key: "validation", label: "Validation", count: summary.split.validation },
            { key: "test", label: "Testing", count: summary.split.test }
        ];
        splitRows.forEach((row) => {
            row.width = Number((row.count / splitTotal * 100).toFixed(4));
            row.percent = row.count / splitTotal * 100;
        });
        splitRows[2].width = 100 - splitRows[0].width - splitRows[1].width;

        content.innerHTML = `
            <section class="kpi-grid">
                <article class="kpi-card accent"><div class="kpi-head"><span>Tổng số mẫu</span><span class="kpi-icon">DS</span></div><strong>${summary.total_samples}</strong><p>${summary.dataset}</p></article>
                <article class="kpi-card"><div class="kpi-head"><span>Kích thước ảnh</span><span class="kpi-icon neutral">8×8</span></div><strong>64</strong><p>pixels / 64 đặc trưng</p></article>
                <article class="kpi-card"><div class="kpi-head"><span>Số lớp</span><span class="kpi-icon teal">0–9</span></div><strong>${summary.num_classes}</strong><p>Chữ số 0 đến 9</p></article>
                <article class="kpi-card"><div class="kpi-head"><span>Tập Test</span><span class="kpi-icon neutral">TS</span></div><strong>${summary.split.test}</strong><p>Mẫu kiểm tra</p></article>
            </section>
            <section class="content-grid">
                <article class="card">
                    <div class="card-header"><div><span class="section-kicker">Distribution</span><h2>Phân chia dữ liệu</h2></div><span class="pill ${splitMatches ? "status-ok" : "status-warning"}">${splitMatches ? "Khớp tổng mẫu" : "Không khớp"}</span></div>
                    <div class="split-total"><span>Tổng số mẫu</span><strong>${splitTotal.toLocaleString("vi-VN")}</strong></div>
                    <div class="split-bar" aria-hidden="true">${splitRows.map((row) => `<span class="split-segment ${row.key}" style="width:${row.width.toFixed(4)}%" title="${row.label}: ${row.count.toLocaleString("vi-VN")} mẫu (${row.percent.toFixed(1)}%)"></span>`).join("")}</div>
                    <div class="split-legend" role="list" aria-label="Chi tiết phân chia dữ liệu">
                        ${splitRows.map((row) => `<div class="split-legend-item" role="listitem"><span class="split-dot ${row.key}" aria-hidden="true"></span><span class="split-name">${row.label}</span><strong>${row.count.toLocaleString("vi-VN")} <small>${row.percent.toFixed(1)}%</small></strong></div>`).join("")}
                    </div>
                    <p class="muted-copy">Tổng tập: ${splitTotal} mẫu ${splitMatches ? "= summary.json" : `khác summary.json (${summary.total_samples} mẫu)`}.</p>
                </article>
                <article class="card">
                    <div class="card-header"><div><span class="section-kicker">Availability</span><h2>Dữ liệu ảnh và phân bố lớp</h2></div></div>
                    <p class="muted-copy">Artifacts hiện chưa có số lượng mẫu của từng chữ số hoặc danh sách ảnh mẫu 0–9. Giao diện không tạo biểu đồ phân bố hoặc ảnh minh họa giả.</p>
                </article>
                <article class="card">
                    <div class="card-header"><div><span class="section-kicker">Image to vector</span><h2>Ảnh 8×8 thành 64 đặc trưng</h2></div></div>
                    <p class="muted-copy">Mỗi ảnh được biểu diễn bởi 8 hàng × 8 cột. Giá trị của 64 pixel được làm phẳng theo thứ tự hàng để tạo vector đầu vào kích thước <strong>[1, 64]</strong>.</p>
                </article>
                <article class="card">
                    <div class="card-header"><div><span class="section-kicker">Normalization</span><h2>Chuẩn hóa pixel</h2></div></div>
                    <p class="muted-copy">Dữ liệu <code>load_digits</code> có pixel gốc trong khoảng 0–16. Pipeline huấn luyện chia giá trị pixel cho 16; mô hình nhận đầu vào float trong khoảng tương ứng <strong>[0, 1]</strong>.</p>
                </article>
            </section>`;
    }

    function experimentTable(rows, firstLabel, firstKey) {
        return `<div class="table-wrap"><table><thead><tr><th>${firstLabel}</th><th>Validation Accuracy</th><th>Validation Macro-F1</th><th>Best Epoch</th></tr></thead><tbody>${rows.map((row) => `<tr><td>${row[firstKey]}</td><td>${row.valAccuracy.toFixed(4)} <small>(${formatPercent(row.valAccuracy)})</small></td><td>${row.valMacroF1.toFixed(4)}</td><td>${row.bestEpoch}</td></tr>`).join("")}</tbody></table></div>`;
    }

    function neuronsView() {
        const bestAccuracy = data.neuronExperiments.reduce((best, row) => row.valAccuracy > best.valAccuracy ? row : best);
        const bestF1 = data.neuronExperiments.reduce((best, row) => row.valMacroF1 > best.valMacroF1 ? row : best);
        const table = `<div class="table-wrap"><table><thead><tr><th>Số neuron</th><th>Validation Accuracy</th><th>Validation Macro-F1</th><th>Best Epoch</th><th>Số tham số</th></tr></thead><tbody>${data.neuronExperiments.map((row) => {
            const parameters = (64 + 1) * row.neurons + (row.neurons + 1) * 10;
            const highlightAccuracy = row.neurons === bestAccuracy.neurons;
            const highlightF1 = row.neurons === bestF1.neurons;
            return `<tr class="${highlightAccuracy || highlightF1 ? "highlight-row" : ""}"><td><strong>${row.neurons}</strong>${highlightAccuracy ? '<span class="best-tag">Best Accuracy</span>' : ""}${highlightF1 ? '<span class="best-tag teal-tag">Best F1</span>' : ""}</td><td>${formatPercent(row.valAccuracy)}</td><td>${row.valMacroF1.toFixed(4)}</td><td>${row.bestEpoch}</td><td>${parameters.toLocaleString("en-US")}</td></tr>`;
        }).join("")}</tbody></table></div>`;
        content.innerHTML = `
            <section class="card">${table}</section>
            ${lineChart(data.neuronExperiments, "neurons", "Số neuron", "Neuron Experiments")}
            <article class="card note-card">
                <h2>Nhận xét thực nghiệm</h2>
                <p>Accuracy cao nhất: <strong>${bestAccuracy.neurons} neuron</strong> (${formatPercent(bestAccuracy.valAccuracy)}). Macro-F1 cao nhất: <strong>${bestF1.neurons} neuron</strong> (${bestF1.valMacroF1.toFixed(4)}).</p>
                <p>Khi số neuron tăng từ 16 đến 128, cả Validation Accuracy và Macro-F1 đều tăng trong dữ liệu hiện có: 91.67% → 94.72% và 0.9162 → 0.9470. Đây cho thấy cấu hình 128 neuron đạt kết quả validation cao nhất trong phạm vi thực nghiệm; kết quả không chứng minh sức mạnh luôn tốt hơn với dữ liệu mới.</p>
            </article>`;
    }

    function learningRateView() {
        const best = data.learningRateExperiments.reduce((winner, row) =>
            row.valAccuracy > winner.valAccuracy ? row : winner
        );
        const table = `<div class="table-wrap"><table><thead><tr><th>Learning rate</th><th>Validation Accuracy</th><th>Validation Macro-F1</th><th>Best Epoch</th></tr></thead><tbody>${data.learningRateExperiments.map((row) => `<tr class="${row.learningRate === best.learningRate ? "highlight-row" : ""}"><td><strong>${row.learningRate}</strong>${row.learningRate === best.learningRate ? '<span class="best-tag">Best</span>' : ""}</td><td>${formatPercent(row.valAccuracy)}</td><td>${row.valMacroF1.toFixed(4)}</td><td>${row.bestEpoch}</td></tr>`).join("")}</tbody></table></div>`;
        content.innerHTML = `
            <section class="card">${table}</section>
            ${lineChart(data.learningRateExperiments, "learningRate", "Learning rate", "Learning Rate Experiments")}
            <article class="card note-card">
                <h2>Ảnh hưởng của Learning Rate</h2>
                <p>Learning rate tốt nhất trong thực nghiệm: <strong>${best.learningRate}</strong>, đạt <strong>${formatPercent(best.valAccuracy)}</strong> Accuracy và <strong>${best.valMacroF1.toFixed(4)}</strong> Macro-F1.</p>
                <p>Từ 0.001 lên 0.1, Validation Accuracy tăng 76.11% → 97.22%; Macro-F1 tăng 0.7494 → 0.9726. Learning rate 0.001 có thể khiến quá trình tối ưu cập nhật chậm và cần nhiều epoch hơn để hội tụ. Learning rate 0.1 là giá trị được chọn trong cấu hình hiện có.</p>
            </article>`;
    }

    function comparisonView() {
        const results = comparisonResults();
        content.innerHTML = `
            <section class="card table-card">
                <div class="card-header">
                    <div><span class="section-kicker">final_results.csv</span><h2>Bảng so sánh Test</h2></div>
                </div>
                <div class="table-wrap">
                    <table>
                        <thead><tr><th>Mô hình</th><th>Test Accuracy</th><th>Test Macro-F1</th></tr></thead>
                        <tbody>${results.map((row) => `
                            <tr>
                                <td>${row.model}</td>
                                <td>${formatPercent(row.accuracy)}</td>
                                <td>${row.macroF1.toFixed(4)}</td>
                            </tr>`).join("")}</tbody>
                    </table>
                </div>
            </section>
            <section class="card chart-card">
                <div class="card-header">
                    <div><span class="section-kicker">Test metrics</span><h2>Accuracy và Macro-F1</h2></div>
                </div>
                <div class="model-bars">${results.map((row) => `
                    <div class="model-bar-row">
                        <span>${row.model}</span>
                        <div>
                            <b>Accuracy</b>
                            <div class="progress-track"><div class="progress mlp" style="width:${row.accuracy * 100}%"></div></div>
                            <strong>${formatPercent(row.accuracy)}</strong>
                        </div>
                        <div>
                            <b>Macro-F1</b>
                            <div class="progress-track"><div class="progress logistic" style="width:${row.macroF1 * 100}%"></div></div>
                            <strong>${row.macroF1.toFixed(4)}</strong>
                        </div>
                    </div>`).join("")}
                </div>
            </section>`;
    }

    function confusionMatrix(matrix) {
        const max = Math.max(...matrix.flat());
        return `<table class="confusion-table"><thead><tr><th></th>${matrix.map((_, index) => `<th>${index}</th>`).join("")}</tr></thead><tbody>${matrix.map((row, rowIndex) => `<tr><th>${rowIndex}</th>${row.map((value) => `<td style="background:rgba(49,87,213,${0.08 + (value / max) * 0.72})" class="${value === 0 ? "zero" : ""}">${value}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
    }

    function renderMisclassifiedResults(section) {
        if (!misclassifiedData || !section) return;
        const { stats, examples } = misclassifiedData;
        section.innerHTML = `
            <div class="misclassified-stats" aria-label="Thống kê dự đoán sai">
                <article><span>Tổng ảnh Test</span><strong>${stats.test_count}</strong></article>
                <article><span>MLP dự đoán sai</span><strong>${stats.mlp_wrong_count}</strong></article>
                <article><span>Logistic dự đoán sai</span><strong>${stats.logistic_wrong_count}</strong></article>
                <article><span>Cả hai cùng sai</span><strong>${stats.both_wrong_count}</strong></article>
            </div>
            <div class="misclassified-filters">
                <label>Nhóm lỗi
                    <select id="misclassified-kind">
                        <option value="all">Tất cả ảnh dự đoán sai</option>
                        <option value="mlp">Chỉ MLP dự đoán sai</option>
                        <option value="logistic">Chỉ Logistic Regression dự đoán sai</option>
                        <option value="both">Cả hai mô hình cùng sai</option>
                    </select>
                </label>
                <label>Nhãn thực tế
                    <select id="misclassified-label">
                        <option value="all">Tất cả nhãn</option>
                        ${Array.from({ length: 10 }, (_, label) => `<option value="${label}">${label}</option>`).join("")}
                    </select>
                </label>
            </div>
            <div class="misclassified-grid" id="misclassified-grid"></div>
            <div class="misclassified-pagination">
                <span id="misclassified-count" aria-live="polite"></span>
                <button class="secondary-button" id="misclassified-more" type="button">Xem thêm</button>
            </div>`;

        const kindFilter = section.querySelector("#misclassified-kind");
        const labelFilter = section.querySelector("#misclassified-label");
        const grid = section.querySelector("#misclassified-grid");
        const count = section.querySelector("#misclassified-count");
        const moreButton = section.querySelector("#misclassified-more");
        const pageSize = 12;
        let visibleCount = pageSize;

        function updateCards(resetPage = true) {
            if (resetPage) visibleCount = pageSize;
            const kind = kindFilter.value;
            const selectedLabel = labelFilter.value;
            const filtered = examples.filter((example) => {
                const kindMatches = kind === "all"
                    || (kind === "mlp" && !example.mlp_correct)
                    || (kind === "logistic" && !example.logistic_correct)
                    || (kind === "both" && !example.mlp_correct && !example.logistic_correct);
                const labelMatches = selectedLabel === "all" || example.true_label === Number(selectedLabel);
                return kindMatches && labelMatches;
            });
            const visible = filtered.slice(0, visibleCount);

            grid.innerHTML = visible.length ? visible.map((example, index) => `
                <article class="misclassified-card">
                    <div class="misclassified-card-head"><strong>Ảnh ${index + 1}</strong><span>Test index ${example.test_index}</span></div>
                    <img class="misclassified-image" src="${example.image}" alt="Ảnh chữ số 8×8, nhãn thật ${example.true_label}" width="8" height="8">
                    <div class="misclassified-true"><span>Nhãn thực tế</span><strong>${example.true_label}</strong></div>
                    <div class="misclassified-prediction">
                        <span>MLP</span>
                        <strong class="${example.mlp_correct ? "prediction-correct" : "prediction-wrong"}">${example.mlp_prediction} — ${example.mlp_correct ? "Đúng" : "Sai"}</strong>
                        <small>Xác suất ${(example.mlp_confidence * 100).toFixed(1)}%</small>
                    </div>
                    <div class="misclassified-prediction">
                        <span>Logistic Regression</span>
                        <strong class="${example.logistic_correct ? "prediction-correct" : "prediction-wrong"}">${example.logistic_prediction} — ${example.logistic_correct ? "Đúng" : "Sai"}</strong>
                        <small>Xác suất ${(example.logistic_confidence * 100).toFixed(1)}%</small>
                    </div>
                </article>`).join("") : `<div class="misclassified-empty">Không có ảnh phù hợp với bộ lọc đã chọn.</div>`;

            count.textContent = `Hiển thị ${visible.length} / ${filtered.length} ảnh phù hợp`;
            moreButton.hidden = visible.length >= filtered.length;
        }

        kindFilter.addEventListener("change", () => updateCards());
        labelFilter.addEventListener("change", () => updateCards());
        moreButton.addEventListener("click", () => {
            visibleCount += pageSize;
            updateCards(false);
        });
        updateCards();
    }

    async function loadMisclassifiedResults() {
        const section = content.querySelector("#misclassified-results");
        if (!section) return;
        if (misclassifiedData) {
            renderMisclassifiedResults(section);
            return;
        }

        try {
            if (!misclassifiedRequest) {
                misclassifiedRequest = (async () => {
                    const response = await fetch("/api/misclassified");
                    const result = await response.json();
                    if (!response.ok) throw new Error(result.error || "Không thể tải ảnh dự đoán sai.");
                    return result;
                })();
            }
            misclassifiedData = await misclassifiedRequest;
            renderMisclassifiedResults(content.querySelector("#misclassified-results"));
        } catch (error) {
            const currentSection = content.querySelector("#misclassified-results");
            if (currentSection) {
                currentSection.innerHTML = `<p class="misclassified-error">${String(error.message).replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" })[character])}</p>`;
            }
        } finally {
            misclassifiedRequest = null;
        }
    }

    function confusionView() {
        const analysis = window.MLP_ANALYSIS;
        const matrices = {
            MLP: analysis.confusion_mlp,
            "Logistic Regression": analysis.confusion_logistic
        };
        const reports = analysis.classification_reports;

        function parsedMatrix(csvRows) {
            return csvRows.slice(1).map((row) => row.map((value) => Number(value)));
        }

        function modelMatrix(modelName) {
            return parsedMatrix(matrices[modelName]);
        }

        function misclassifications(modelName) {
            const matrix = modelMatrix(modelName);
            const result = [];
            for (let actual = 0; actual < matrix.length; actual++) {
                for (let predicted = 0; predicted < matrix[actual].length; predicted++) {
                    if (actual !== predicted && matrix[actual][predicted] > 0) {
                        result.push({
                            actual,
                            predicted,
                            count: matrix[actual][predicted]
                        });
                    }
                }
            }
            return result.sort((a, b) => b.count - a.count || a.actual - b.actual || a.predicted - b.predicted);
        }

        function totalErrors(modelName) {
            const matrix = modelMatrix(modelName);
            let total = 0;
            matrix.forEach((row, actual) => {
                row.forEach((value, predicted) => {
                    if (actual !== predicted) total += value;
                });
            });
            return total;
        }

        function reportRows(modelName) {
            const report = reports[modelName];
            return Array.from({ length: 10 }, (_, digit) => report[String(digit)]);
        }

        function modelTab(modelName, hidden) {
            const matrix = modelMatrix(modelName);
            const errors = misclassifications(modelName);
            const top = errors[0];
            const report = reportRows(modelName);
            const recallValues = report.map((row) => Number(row.recall));
            const f1Values = report.map((row) => Number(row["f1-score"]));
            const highestRecall = recallValues.indexOf(Math.max(...recallValues));
            const lowestRecall = recallValues.indexOf(Math.min(...recallValues));
            const lowestF1 = f1Values.indexOf(Math.min(...f1Values));

            return `
                <div class="analysis-model-panel" data-analysis-model="${modelName}" ${hidden ? "hidden" : ""}>
                    <section class="confusion-grid">
                        <article class="card">
                            <div class="card-header"><div><span class="section-kicker">${modelName === "MLP" ? "confusion_matrix_mlp.csv" : "confusion_matrix_logistic.csv"}</span><h2>Ma trận ${modelName}</h2></div></div>
                            <div class="table-scroll">${confusionMatrix(matrix)}</div>
                        </article>
                        <article class="card">
                            <div class="card-header"><div><span class="section-kicker">Error pairs</span><h2>Các cặp nhầm lẫn</h2></div><span class="pill">${totalErrors(modelName)} lỗi</span></div>
                            <div class="table-wrap"><table><thead><tr><th>Nhãn thật</th><th>Nhãn dự đoán</th><th>Số lần nhầm</th></tr></thead><tbody>
                                ${errors.length ? errors.map((row) => `<tr><td>${row.actual}</td><td>${row.predicted}</td><td><strong>${row.count}</strong></td></tr>`).join("") : `<tr><td colspan="3">Không có ô nhầm lẫn ngoài đường chéo.</td></tr>`}
                            </tbody></table></div>
                        </article>
                    </section>
                    <section class="card table-card">
                        <div class="card-header"><div><span class="section-kicker">classification_reports.json</span><h2>Classification Report — ${modelName}</h2></div></div>
                        <div class="table-wrap"><table><thead><tr><th>Chữ số</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr></thead><tbody>
                            ${report.map((row, digit) => `<tr><td><strong>${digit}</strong></td><td>${Number(row.precision).toFixed(4)}</td><td>${Number(row.recall).toFixed(4)}</td><td>${Number(row["f1-score"]).toFixed(4)}</td><td>${Number(row.support)}</td></tr>`).join("")}
                        </tbody></table></div>
                    </section>
                    <article class="card note-card">
                        <h2>Nhận xét tự động — ${modelName}</h2>
                        <ul class="insight-list">
                            <li>Chữ số có Recall cao nhất: <strong>${highestRecall}</strong> (${recallValues[highestRecall].toFixed(4)}).</li>
                            <li>Chữ số có Recall thấp nhất: <strong>${lowestRecall}</strong> (${recallValues[lowestRecall].toFixed(4)}).</li>
                            <li>Chữ số có F1-score thấp nhất: <strong>${lowestF1}</strong> (${f1Values[lowestF1].toFixed(4)}).</li>
                            <li>Cặp nhầm nhiều nhất: <strong>${top.actual} → ${top.predicted}</strong>, ${top.count} lần.</li>
                        </ul>
                    </article>
                </div>`;
        }

        const mlpErrors = misclassifications("MLP");
        const logisticErrors = misclassifications("Logistic Regression");
        const mlpTop = mlpErrors[0];
        const logisticTop = logisticErrors[0];
        const comparisonText = `MLP có ${totalErrors("MLP")} trường hợp nhầm; Logistic Regression có ${totalErrors("Logistic Regression")} trường hợp nhầm. Cặp nhiều nhất của MLP là ${mlpTop.actual} → ${mlpTop.predicted} (${mlpTop.count} lần); của Logistic Regression là ${logisticTop.actual} → ${logisticTop.predicted} (${logisticTop.count} lần).`;

        content.innerHTML = `
            <div class="analysis-toolbar" role="tablist" aria-label="Chọn mô hình phân tích">
                <button type="button" class="analysis-tab active" data-analysis-tab="MLP" role="tab" aria-selected="true">MLP</button>
                <button type="button" class="analysis-tab" data-analysis-tab="Logistic Regression" role="tab" aria-selected="false">Logistic Regression</button>
            </div>
            ${modelTab("MLP")}
            ${modelTab("Logistic Regression", true)}
            <article class="card note-card comparison-insight"><h2>So sánh lỗi hai mô hình</h2><p>${comparisonText}</p></article>
            <article class="card note-card misclassified-section">
                <div class="card-header"><div><span class="section-kicker">Test samples</span><h2>Ảnh dự đoán sai</h2></div></div>
                <div id="misclassified-results"><div class="loading-state"><span class="spinner"></span><strong>Đang tải dự đoán trên tập Test...</strong></div></div>
            </article>
            <article class="card note-card"><h2>Cách đọc ma trận</h2><p>Hàng biểu thị nhãn thật, cột biểu thị nhãn dự đoán. Các ô ngoài đường chéo là trường hợp phân loại nhầm. Macro-F1 là trung bình F1-score của 10 lớp với trọng số ngang nhau.</p></article>`;

        loadMisclassifiedResults();

        content.querySelectorAll("[data-analysis-tab]").forEach((tab) => {
            tab.addEventListener("click", () => {
                content.querySelectorAll("[data-analysis-tab]").forEach((item) => {
                    const active = item === tab;
                    item.classList.toggle("active", active);
                    item.setAttribute("aria-selected", String(active));
                });
                content.querySelectorAll("[data-analysis-model]").forEach((panel) => {
                    panel.hidden = panel.dataset.analysisModel !== tab.dataset.analysisTab;
                });
            });
        });
    }

    function escapeHtml(value) {
        return String(value).replace(/[&<>"']/g, (character) => ({
            "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;"
        })[character]);
    }

    function validateInferenceResult(result) {
        return result && result.source && result.source.width > 0 && result.source.height > 0
            && Array.isArray(result.preprocessing_steps) && result.preprocessing_steps.length >= 4
            && Array.isArray(result.input_matrix) && result.input_matrix.length === 8
            && Array.isArray(result.input_vector) && result.input_vector.length === 64
            && Array.isArray(result.hidden_pre_activation) && result.hidden_pre_activation.length === 128
            && Array.isArray(result.hidden_activation) && result.hidden_activation.length === 128
            && Array.isArray(result.hidden_weights) && result.hidden_weights.length === 128
            && Array.isArray(result.logits) && result.logits.length === 10
            && Array.isArray(result.probabilities) && result.probabilities.length === 10;
    }

    function renderPixelGrid(result, className = "") {
        return `<div class="pixel-grid ${className}" role="grid" aria-label="Ma trận pixel 8 nhân 8">${result.input_matrix.flatMap((row, rowIndex) => row.map((value, columnIndex) => {
            const index = rowIndex * 8 + columnIndex;
            const intensity = Math.min(1, Math.max(0, Number(value) / 16));
            return `<button type="button" class="pixel-cell" role="gridcell" data-feature="${index}" title="Pixel hàng ${rowIndex + 1}, cột ${columnIndex + 1} · x[${index}] = ${Number(value).toFixed(3)}" style="--pixel-alpha:${(0.08 + intensity * 0.78).toFixed(3)}">${Number(value).toFixed(1)}</button>`;
        })).join("")}</div>`;
    }

    function featureSelectionMarkup() {
        return `<p class="feature-selection" aria-live="polite">Chọn một ô trong ma trận để xem feature tương ứng trong vector 64 chiều.</p>`;
    }

    function networkSvg(result, selectedNeuron, selectedFeature) {
        const inputPoint = (index) => ({ x: 82, y: 34 + Math.floor(index / 8) * 40 });
        const hiddenPoint = (index) => ({ x: 320 + (index % 16) * 17, y: 34 + Math.floor(index / 16) * 48 });
        const outputPoint = (index) => ({ x: 738, y: 30 + index * 38 });
        const maxActivation = Math.max(...result.hidden_activation, 0.000001);
        const maxInput = Math.max(...result.input_vector, 0.000001);
        const edgeLines = [];

        if (selectedNeuron !== null) {
            const target = hiddenPoint(selectedNeuron);
            const weights = result.hidden_weights[selectedNeuron];
            const maxWeight = Math.max(...weights.map((value) => Math.abs(value)), 0.000001);
            weights.forEach((weight, index) => {
                const source = inputPoint(index);
                edgeLines.push(`<line x1="${source.x + 9}" y1="${source.y}" x2="${target.x - 7}" y2="${target.y}" class="network-edge ${weight >= 0 ? "positive" : "negative"}" style="--edge-alpha:${(0.12 + Math.abs(weight) / maxWeight * 0.68).toFixed(3)}"/>`);
            });
            if (Array.isArray(result.output_weights)) {
                const outgoing = result.output_weights.map((row) => row[selectedNeuron]);
                const maxOutgoing = Math.max(...outgoing.map((value) => Math.abs(value)), 0.000001);
                outgoing.forEach((weight, index) => {
                    const source = hiddenPoint(selectedNeuron);
                    const targetOutput = outputPoint(index);
                    edgeLines.push(`<line x1="${source.x + 7}" y1="${source.y}" x2="${targetOutput.x - 13}" y2="${targetOutput.y}" class="network-edge ${weight >= 0 ? "positive" : "negative"}" style="--edge-alpha:${(0.16 + Math.abs(weight) / maxOutgoing * 0.7).toFixed(3)}"/>`);
                });
            }
        } else {
            edgeLines.push(`<path d="M 95 174 C 190 174, 218 174, 311 174" class="network-bundle"/><path d="M 590 174 C 650 174, 665 174, 723 174" class="network-bundle"/>`);
        }

        const inputs = result.input_vector.map((value, index) => {
            const point = inputPoint(index);
            const alpha = 0.16 + Math.min(1, Number(value) / maxInput) * 0.72;
            return `<circle cx="${point.x}" cy="${point.y}" r="8" class="network-node input-node ${selectedFeature === index ? "selected" : ""}" data-feature="${index}" style="--node-alpha:${alpha.toFixed(3)}"><title>Input x[${index}] = ${Number(value).toFixed(4)}</title></circle>`;
        }).join("");
        const hidden = result.hidden_activation.map((value, index) => {
            const point = hiddenPoint(index);
            const alpha = 0.12 + Math.min(1, Number(value) / maxActivation) * 0.82;
            return `<circle cx="${point.x}" cy="${point.y}" r="6" class="network-node hidden-node ${selectedNeuron === index ? "selected" : ""}" data-neuron="${index}" tabindex="0" role="button" aria-label="Neuron ẩn ${index}, activation ${Number(value).toFixed(5)}" style="--node-alpha:${alpha.toFixed(3)}"><title>Neuron ${index} · z=${Number(result.hidden_pre_activation[index]).toFixed(5)} · ReLU=${Number(value).toFixed(5)}</title></circle>`;
        }).join("");
        const outputs = result.probabilities.map((value, index) => {
            const point = outputPoint(index);
            return `<g class="output-node-wrap ${index === result.digit ? "predicted" : ""}"><circle cx="${point.x}" cy="${point.y}" r="12" class="network-node output-node" data-digit="${index}" style="--node-alpha:${(0.2 + Number(value) * 0.8).toFixed(3)}"><title>Lớp ${index} · ${(Number(value) * 100).toFixed(2)}%</title></circle><text x="${point.x}" y="${point.y + 4}" text-anchor="middle" class="network-digit">${index}</text></g>`;
        }).join("");

        return `<svg id="network-svg" class="network-svg" viewBox="0 0 780 390" role="img" aria-label="Sơ đồ mạng gồm 64 đầu vào, 128 neuron ẩn và 10 đầu ra">
            <text x="82" y="18" text-anchor="middle" class="network-label">Input · 64</text><text x="455" y="18" text-anchor="middle" class="network-label">Hidden · 128</text><text x="738" y="18" text-anchor="middle" class="network-label">Output · 10</text>
            <g>${edgeLines.join("")}</g><g>${inputs}</g><g>${hidden}</g><g>${outputs}</g>
        </svg>`;
    }

    function neuronDetails(result, index) {
        const weights = result.hidden_weights[index];
        const terms = weights.map((weight, feature) => ({
            feature,
            input: Number(result.input_vector[feature]),
            weight: Number(weight),
            contribution: Number(result.input_vector[feature]) * Number(weight)
        })).sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, 5);
        const bias = Number(result.hidden_bias[index]);
        return `<div class="neuron-detail-grid">
            <div><span>Neuron</span><strong>h[${index}]</strong></div>
            <div><span>Trước ReLU · z</span><strong>${Number(result.hidden_pre_activation[index]).toFixed(6)}</strong></div>
            <div><span>Sau ReLU · a</span><strong>${Number(result.hidden_activation[index]).toFixed(6)}</strong></div>
        </div><p class="muted-copy">z = Σ(xᵢ × wᵢ) + b, với b = ${bias.toFixed(6)} → ${Number(result.hidden_pre_activation[index]).toFixed(6)}; ReLU(z) = max(0, z) = ${Number(result.hidden_activation[index]).toFixed(6)}.</p>
        <div class="table-wrap"><table><thead><tr><th>Feature</th><th>Pixel x</th><th>Trọng số w</th><th>Đóng góp x × w</th></tr></thead><tbody>${terms.map((term) => `<tr><td>x[${term.feature}]</td><td>${term.input.toFixed(3)}</td><td>${term.weight.toFixed(5)}</td><td>${term.contribution.toFixed(5)}</td></tr>`).join("")}</tbody></table></div>`;
    }

    function inferenceStepMarkup(result, index) {
        const steps = [
            {
                title: "Ảnh đầu vào",
                what: "Đây là ảnh chữ số người dùng vừa tải lên. Hệ thống đọc ảnh và giữ thông tin kích thước, định dạng; MLP chưa nhận ảnh như một hình trực quan.",
                why: "Máy tính cần biểu diễn hình ảnh bằng số trước khi có thể thực hiện phép tính."
            },
            {
                title: "Tiền xử lý ảnh",
                what: "Pipeline thực tế đọc ảnh, chuyển grayscale, tìm vùng nét theo ngưỡng, crop nếu có vùng nét, đặt vào canvas vuông, resize 8×8 rồi đảo màu/đưa pixel về thang 0–16.",
                why: "Chuẩn hóa kích thước và hướng sáng tối giúp ảnh có đúng dạng mà mô hình nhận được. Các ảnh bên dưới là ảnh trung gian được lưu trực tiếp từ từng bước xử lý."
            },
            {
                title: "Flatten · ma trận thành vector",
                what: "8 hàng × 8 cột được đọc lần lượt theo từng hàng để tạo đúng vector 64 giá trị đưa vào tầng đầu tiên.",
                why: "Linear layer nhận một danh sách đặc trưng có thứ tự, không nhận cấu trúc ảnh 2D. Nhấn ô pixel để nối nó với phần tử vector tương ứng."
            },
            {
                title: "Hidden Layer · 128 neuron",
                what: "Mỗi neuron tính z = Wx + b từ 64 giá trị đầu vào rồi áp dụng ReLU: a = max(0, z). Màu đậm hơn biểu thị activation lớn hơn trong lần dự đoán này.",
                why: "Các neuron học những tổ hợp pixel khác nhau. Chọn neuron để xem z, kết quả ReLU và các đóng góp pixel có độ lớn cao nhất; đường nối được tô theo trọng số thật của mô hình."
            },
            {
                title: "Output Layer · 10 lớp",
                what: "Mười logits thật được tính từ hidden activations. Softmax chuyển logits thành xác suất; thanh màu biểu diễn xác suất của từng chữ số.",
                why: "Logit là điểm số thô, chưa phải xác suất. Softmax chuẩn hóa chúng để tổng xác suất của 10 lớp bằng 1."
            },
            {
                title: "Kết quả cuối cùng",
                what: "Kết quả là lớp có xác suất lớn nhất (argmax), cùng ảnh đầu vào, độ tin cậy và thời gian xử lý của request.",
                why: "Đây là câu trả lời cuối cùng của mô hình cho đúng ảnh đang xem; dữ liệu này được thay mới sau mỗi lần dự đoán thành công."
            }
        ];
        const step = steps[index];
        let body = "";

        if (index === 0) {
            body = `<div class="inference-source"><img src="${result.previewUrl}" alt="Ảnh đầu vào ${escapeHtml(result.source.filename)}"><dl><div><dt>Tên ảnh</dt><dd>${escapeHtml(result.source.filename)}</dd></div><div><dt>Kích thước ban đầu</dt><dd>${result.source.width} × ${result.source.height} px</dd></div><div><dt>Định dạng</dt><dd>${escapeHtml(result.source.format)}</dd></div></dl></div>`;
        } else if (index === 1) {
            body = `<div class="preprocess-gallery">${result.preprocessing_steps.map((stage) => `<figure><img src="${stage.image}" alt="${escapeHtml(stage.label)}" class="${stage.width === 8 && stage.height === 8 ? "tiny-stage" : ""}"><figcaption><strong>${escapeHtml(stage.label)}</strong><span>${stage.width} × ${stage.height} px${stage.width === 8 && stage.height === 8 ? " · giá trị đầu vào thật" : " · ảnh xem trước có thể được thu nhỏ để hiển thị"}</span></figcaption></figure>`).join("")}</div><h4>Ma trận grayscale 8×8 thực tế</h4>${renderPixelGrid(result, "large-pixels")}${featureSelectionMarkup()}`;
        } else if (index === 2) {
            body = `<div class="flatten-equation"><strong>8 × 8 = 64 features</strong><span>Thứ tự làm phẳng: trái → phải, trên → dưới</span></div><div class="flatten-layout"><div><h4>Ma trận pixel</h4>${renderPixelGrid(result)}${featureSelectionMarkup()}</div><div><h4>Vector x · 64 giá trị</h4><div class="feature-vector">${result.input_vector.map((value, feature) => `<button type="button" class="vector-value" data-feature="${feature}" title="Feature ${feature}">x[${feature}] <strong>${Number(value).toFixed(3)}</strong></button>`).join("")}</div></div></div>`;
        } else if (index === 3) {
            body = `<div class="network-legend"><span><i class="legend-input"></i>Input feature</span><span><i class="legend-hidden"></i>Activation thấp → cao</span><span><i class="legend-positive"></i>Trọng số dương</span><span><i class="legend-negative"></i>Trọng số âm</span></div><p class="muted-copy">Sơ đồ gộp kết nối ở trạng thái ban đầu để dễ đọc. Chọn một neuron ẩn để xem 64 kết nối đầu vào và 10 kết nối đầu ra với trọng số thực tế.</p><div class="network-scroll">${networkSvg(result, null, null)}</div><div class="neuron-detail" id="neuron-detail"><strong>Khám phá neuron ẩn</strong><p>Chọn một trong 128 nút ở giữa để xem phép tính thật của neuron đó.</p></div>`;
        } else if (index === 4) {
            const maxProbability = Math.max(...result.probabilities);
            body = `<div class="output-neurons">${result.probabilities.map((value, digit) => `<article class="output-neuron ${digit === result.digit ? "winner" : ""}"><div class="output-neuron-title"><strong>Neuron ${digit}</strong><span>${digit === result.digit ? "Cao nhất" : `Logit ${Number(result.logits[digit]).toFixed(4)}`}</span></div><div class="progress-track"><div class="progress mlp" style="width:${(Number(value) * 100).toFixed(3)}%"></div></div><div class="output-values"><span>Logit: ${Number(result.logits[digit]).toFixed(6)}</span><strong>${(Number(value) * 100).toFixed(3)}%</strong></div></article>`).join("")}</div><p class="probability-sum">Tổng xác suất: ${result.probabilities.reduce((sum, value) => sum + Number(value), 0).toFixed(8)} · lớn nhất: ${(maxProbability * 100).toFixed(3)}%</p><p class="formula-note">P(y=i) = exp(zᵢ) / Σ exp(zⱼ)</p>`;
        } else {
            body = `<div class="final-prediction"><img src="${result.previewUrl}" alt="Ảnh đầu vào"><div><span>Mô hình dự đoán</span><strong>${result.digit}</strong><b>${(Number(result.probability) * 100).toFixed(2)}% xác suất</b><small>Thời gian xử lý: ${Number(result.processing_ms).toFixed(2)} ms</small></div></div><p class="formula-note">Prediction = argmax(P) = ${result.digit}</p>`;
        }

        return `<article class="inference-step-card" data-step-card="${index}"><header><span>Bước ${index + 1} / 6</span><h3>${step.title}</h3></header><div class="what-why"><section><strong>A. What happens?</strong><p>${step.what}</p></section><section><strong>B. Why does it matter?</strong><p>${step.why}</p></section></div><div class="inference-step-body">${body}</div></article>`;
    }

    function mountInferenceVisualization(output, result) {
        output.querySelector("#inference-panel")?.remove();
        const panel = document.createElement("section");
        panel.className = "inference-panel";
        panel.id = "inference-panel";
        panel.hidden = true;
        panel.innerHTML = `<div class="inference-panel-header"><div><span class="section-kicker">MLP inference · dữ liệu lần dự đoán này</span><h3>Quy trình nhận dạng từng bước</h3></div><button type="button" class="secondary-button" id="collapse-inference">Thu gọn</button></div><div class="inference-progress-row"><span id="inference-step-label">Bước 1 / 6</span><div class="inference-progress-track"><div id="inference-progress" class="inference-progress-fill" style="width:16.67%"></div></div></div><div class="inference-controls"><button type="button" class="secondary-button" id="inference-prev" disabled>← Bước trước</button><button type="button" class="secondary-button" id="inference-next">Bước tiếp theo →</button><button type="button" class="secondary-button" id="inference-all">Xem toàn bộ quy trình</button></div><div id="inference-step-list"></div>`;
        output.append(panel);

        let currentStep = 0;
        let showAll = false;
        let selectedNeuron = null;
        let selectedFeature = null;
        let closeTimer = null;
        const toggle = output.querySelector("#show-inference");
        const list = panel.querySelector("#inference-step-list");
        const renderSteps = () => {
            list.innerHTML = showAll
                ? Array.from({ length: 6 }, (_, index) => inferenceStepMarkup({ ...result, previewUrl: result.previewUrl }, index)).join("")
                : inferenceStepMarkup({ ...result, previewUrl: result.previewUrl }, currentStep);
            panel.querySelector("#inference-step-label").textContent = showAll ? "Toàn bộ 6 bước" : `Bước ${currentStep + 1} / 6`;
            panel.querySelector("#inference-progress").style.width = showAll ? "100%" : `${((currentStep + 1) / 6) * 100}%`;
            panel.querySelector("#inference-prev").disabled = showAll || currentStep === 0;
            panel.querySelector("#inference-next").disabled = showAll || currentStep === 5;
            panel.querySelector("#inference-all").textContent = showAll ? "Xem từng bước" : "Xem toàn bộ quy trình";
            if (selectedNeuron !== null) updateNeuronDetail();
            syncFeatureSelection();
        };
        const syncFeatureSelection = () => {
            panel.querySelectorAll("[data-feature]").forEach((element) => {
                element.classList.toggle("is-linked", Number(element.dataset.feature) === selectedFeature);
            });
            const selections = panel.querySelectorAll(".feature-selection");
            if (selectedFeature !== null) {
                const row = Math.floor(selectedFeature / 8) + 1;
                const column = selectedFeature % 8 + 1;
                selections.forEach((selection) => {
                    selection.textContent = `Pixel hàng ${row}, cột ${column} ↔ x[${selectedFeature}] = ${Number(result.input_vector[selectedFeature]).toFixed(4)}.`;
                });
            }
        };
        const updateNeuronDetail = () => {
            const svg = panel.querySelector("#network-svg");
            const detail = panel.querySelector("#neuron-detail");
            if (svg) svg.outerHTML = networkSvg(result, selectedNeuron, selectedFeature);
            if (detail) detail.innerHTML = neuronDetails(result, selectedNeuron);
        };
        const openPanel = () => {
            clearTimeout(closeTimer);
            panel.hidden = false;
            requestAnimationFrame(() => panel.classList.add("is-open"));
            toggle.textContent = "Ẩn quy trình nhận dạng";
            toggle.setAttribute("aria-expanded", "true");
        };
        const closePanel = () => {
            panel.classList.remove("is-open");
            toggle.textContent = "Xem quy trình nhận dạng";
            toggle.setAttribute("aria-expanded", "false");
            closeTimer = setTimeout(() => { panel.hidden = true; }, 320);
        };

        renderSteps();
        toggle.addEventListener("click", () => panel.classList.contains("is-open") ? closePanel() : openPanel());
        panel.querySelector("#collapse-inference").addEventListener("click", closePanel);
        panel.querySelector("#inference-prev").addEventListener("click", () => { currentStep = Math.max(0, currentStep - 1); renderSteps(); });
        panel.querySelector("#inference-next").addEventListener("click", () => { currentStep = Math.min(5, currentStep + 1); renderSteps(); });
        panel.querySelector("#inference-all").addEventListener("click", () => { showAll = !showAll; renderSteps(); });
        panel.addEventListener("click", (event) => {
            const neuron = event.target.closest("[data-neuron]");
            const feature = event.target.closest("[data-feature]");
            if (neuron) {
                selectedNeuron = Number(neuron.dataset.neuron);
                updateNeuronDetail();
            }
            if (feature) {
                selectedFeature = Number(feature.dataset.feature);
                syncFeatureSelection();
                if (panel.querySelector("#network-svg")) updateNeuronDetail();
            }
        });
    }

    function recognitionView() {
        content.innerHTML = `
            <section class="recognition-grid">
                <article class="card upload-card">
                    <div class="card-header"><div><span class="section-kicker">Image Input</span><h2>Tải ảnh chữ số</h2></div></div>
                    <label class="upload-zone" for="digit-upload" id="upload-zone">
                        <input id="digit-upload" type="file" accept=".png,.jpg,.jpeg,image/png,image/jpeg">
                        <span class="upload-icon">+</span>
                        <strong>Chọn hoặc thả ảnh</strong>
                        <small>PNG, JPG hoặc JPEG · tối đa 10 MB</small>
                    </label>
                    <div id="preview-wrap" class="preview-wrap" hidden><img id="digit-preview" alt="Ảnh chữ số xem trước"></div>
                    <button class="primary-button" id="predict-button" type="button" disabled>Dự đoán</button>
                    <p class="inline-message" id="upload-message" role="status"></p>
                </article>
                <article class="card result-card">
                    <div class="card-header"><div><span class="section-kicker">Prediction</span><h2>Kết quả dự đoán</h2></div></div>
                    <div id="prediction-output" class="missing-state">
                        <strong>Chưa có kết quả</strong>
                        <p>Chọn một ảnh hợp lệ, sau đó nhấn Dự đoán.</p>
                    </div>
                </article>
            </section>`;

        const input = document.getElementById("digit-upload");
        const button = document.getElementById("predict-button");
        const message = document.getElementById("upload-message");
        const output = document.getElementById("prediction-output");
        const zone = document.getElementById("upload-zone");
        let selectedFile = null;
        let previewUrl = null;
        let requestVersion = 0;

        function resetResult() {
            output.classList.add("missing-state");
            output.innerHTML = `<strong>Chưa có kết quả</strong><p>Ảnh đã thay đổi. Nhấn Dự đoán để tạo kết quả và quy trình mới.</p>`;
        }

        function validateAndPreview(file) {
            if (!file) {
                return;
            }
            requestVersion += 1;
            resetResult();
            const allowed = ["image/png", "image/jpeg"];
            const extension = file.name.includes(".") ? file.name.split(".").pop().toLowerCase() : "";
            if (!allowed.includes(file.type) && !["png", "jpg", "jpeg"].includes(extension)) {
                selectedFile = null;
                button.disabled = true;
                if (previewUrl) URL.revokeObjectURL(previewUrl);
                previewUrl = null;
                document.getElementById("preview-wrap").hidden = true;
                message.textContent = "Định dạng không được hỗ trợ. Chỉ chấp nhận PNG, JPG hoặc JPEG.";
                message.className = "inline-message error";
                return;
            }
            if (file.size > 10 * 1024 * 1024) {
                selectedFile = null;
                button.disabled = true;
                if (previewUrl) URL.revokeObjectURL(previewUrl);
                previewUrl = null;
                document.getElementById("preview-wrap").hidden = true;
                message.textContent = "Ảnh vượt quá dung lượng cho phép 10 MB.";
                message.className = "inline-message error";
                return;
            }

            selectedFile = file;
            button.disabled = false;
            message.textContent = "";
            message.className = "inline-message";
            const preview = document.getElementById("digit-preview");
            const wrap = document.getElementById("preview-wrap");
            if (previewUrl) URL.revokeObjectURL(previewUrl);
            previewUrl = URL.createObjectURL(file);
            preview.src = previewUrl;
            wrap.hidden = false;
        }

        input.addEventListener("change", () => validateAndPreview(input.files && input.files[0]));
        zone.addEventListener("dragover", (event) => {
            event.preventDefault();
            zone.classList.add("dragging");
        });
        zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
        zone.addEventListener("drop", (event) => {
            event.preventDefault();
            zone.classList.remove("dragging");
            validateAndPreview(event.dataTransfer.files && event.dataTransfer.files[0]);
        });

        button.addEventListener("click", async () => {
            if (!selectedFile) {
                message.textContent = "Vui lòng chọn ảnh trước khi dự đoán.";
                message.className = "inline-message error";
                return;
            }

            button.disabled = true;
            button.textContent = "Đang xử lý...";
            message.textContent = "";
            output.innerHTML = `<div class="loading-state"><span class="spinner"></span><strong>Đang tải mô hình và xử lý ảnh...</strong></div>`;
            output.classList.remove("missing-state");
            const currentRequest = ++requestVersion;
            const submittedFile = selectedFile;
            const submittedPreviewUrl = previewUrl;

            const form = new FormData();
            form.append("image", submittedFile);
            try {
                const response = await fetch("/api/predict", { method: "POST", body: form });
                const result = await response.json();
                if (currentRequest !== requestVersion) return;
                if (!response.ok) throw new Error(result.error || "Không thể dự đoán ảnh.");
                if (!validateInferenceResult(result)) throw new Error("Phản hồi dự đoán thiếu dữ liệu trực quan hóa hợp lệ.");

                const probabilityBars = result.probabilities.map((value, digit) => `
                    <div class="probability-row ${digit === result.digit ? "selected" : ""}">
                        <span>${digit}</span>
                        <div class="progress-track"><div class="progress mlp" style="width:${value * 100}%"></div></div>
                        <strong>${(value * 100).toFixed(2)}%</strong>
                    </div>`).join("");

                result.previewUrl = submittedPreviewUrl;
                output.innerHTML = `
                    <div class="prediction-summary">
                        <div class="predicted-digit">${result.digit}</div>
                        <div><span>Chữ số dự đoán</span><strong>${(result.probability * 100).toFixed(2)}%</strong></div>
                    </div>
                    ${submittedPreviewUrl ? `<div class="prediction-preview"><img src="${submittedPreviewUrl}" alt="Ảnh đầu vào"></div>` : ""}
                    <div class="probability-list">${probabilityBars}</div>
                    ${typeof result.processing_ms === "number" ? `<p class="processing-time">Thời gian xử lý: ${result.processing_ms} ms</p>` : ""}
                    <button type="button" class="primary-button visualization-toggle" id="show-inference" aria-expanded="false">Xem quy trình nhận dạng</button>`;
                output.classList.remove("missing-state");
                mountInferenceVisualization(output, result);
                message.textContent = "Dự đoán hoàn tất.";
                message.className = "inline-message success";
            } catch (error) {
                if (currentRequest !== requestVersion) return;
                output.classList.add("missing-state");
                output.innerHTML = `<strong>Không thể dự đoán</strong><p>${escapeHtml(error.message)}</p>`;
                message.textContent = error.message;
                message.className = "inline-message error";
            } finally {
                if (currentRequest === requestVersion) {
                    button.disabled = !selectedFile;
                    button.textContent = "Dự đoán";
                }
            }
        });
    }

    function modelView() {
        const inputParams = (64 + 1) * 128;
        const outputParams = (128 + 1) * 10;
        const totalParams = inputParams + outputParams;
        content.innerHTML = `<section class="kpi-grid"><article class="kpi-card accent"><div class="kpi-head"><span>Kiến trúc</span><span class="kpi-icon">MLP</span></div><strong>64 → 128 → 10</strong><p>Input → Hidden → Output</p></article><article class="kpi-card"><div class="kpi-head"><span>Activation</span><span class="kpi-icon neutral">ACT</span></div><strong>${summary.mlp.activation}</strong><p>Tầng ẩn</p></article><article class="kpi-card"><div class="kpi-head"><span>Optimizer</span><span class="kpi-icon teal">OPT</span></div><strong>${summary.mlp.optimizer}</strong><p>Bộ tối ưu</p></article><article class="kpi-card"><div class="kpi-head"><span>Learning rate</span><span class="kpi-icon neutral">LR</span></div><strong>${summary.mlp.learning_rate}</strong><p>Best epoch ${summary.mlp.best_epoch}</p></article></section><section class="content-grid"><article class="card"><div class="card-header"><div><span class="section-kicker">Architecture</span><h2>Sơ đồ tầng</h2></div></div><div class="architecture">${summary.mlp.architecture.map((value, index) => `<div class="layer"><strong>${value}</strong><span>${index === 0 ? "Input" : index === 2 ? "Output" : "Hidden"}</span></div>${index < 2 ? '<div class="arrow">→</div>' : ""}`).join("")}</div></article><article class="card"><div class="card-header"><div><span class="section-kicker">Training config</span><h2>Cấu hình huấn luyện</h2></div></div><dl class="data-list"><div><dt>Input Layer</dt><dd>64</dd></div><div><dt>Hidden Layer</dt><dd>128</dd></div><div><dt>Output Layer</dt><dd>10</dd></div><div><dt>Activation</dt><dd>${summary.mlp.activation}</dd></div><div><dt>Optimizer</dt><dd>${summary.mlp.optimizer}</dd></div><div><dt>Learning rate</dt><dd>${summary.mlp.learning_rate}</dd></div><div><dt>Batch size</dt><dd>${summary.mlp.batch_size}</dd></div><div><dt>Best epoch</dt><dd>${summary.mlp.best_epoch}</dd></div></dl></article><article class="card"><div class="card-header"><div><span class="section-kicker">Parameters</span><h2>Số lượng tham số</h2></div></div><div class="split-list"><div><span>64 → 128</span><strong>${inputParams.toLocaleString("en-US")}</strong></div><div><span>128 → 10</span><strong>${outputParams.toLocaleString("en-US")}</strong></div><div><span>Tổng</span><strong>${totalParams.toLocaleString("en-US")}</strong></div></div></article></section>`;
    }

    const views = {
        overview: overviewView,
        dataset: datasetView,
        neurons: neuronsView,
        "learning-rate": learningRateView,
        comparison: comparisonView,
        confusion: confusionView,
        recognition: recognitionView,
        model: modelView
    };

    function navigate(view) {
        const selected = views[view] ? view : "overview";
        setHeader(selected);
        views[selected]();
        sidebar.classList.remove("open");
        if (location.hash !== "#" + selected) history.replaceState(null, "", "#" + selected);
    }

    document.querySelectorAll("[data-view]").forEach((button) => {
        button.addEventListener("click", () => navigate(button.dataset.view));
    });
    document.querySelector(".menu-toggle").addEventListener("click", () => sidebar.classList.toggle("open"));
    window.addEventListener("hashchange", () => navigate(location.hash.slice(1)));
    navigate(location.hash.slice(1) || "overview");
})();
