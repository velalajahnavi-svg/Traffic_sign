/**
 * Client-side interaction logic for the Traffic Sign Recognition web app:
 * - Drag-and-drop image upload & instant preview
 * - Client-side file type/size validation (JPG, JPEG, PNG, <= 5 MB)
 * - Async fetch to /api/predict with loading indicator
 * - Result card rendering (sign name, category badge, confidence bar, top-3 list)
 * - History search filtering & Clear History confirmation
 * - Supported traffic sign class table search filtering
 */

document.addEventListener("DOMContentLoaded", () => {
    initUploadAndPrediction();
    initHistoryControls();
    initSignCatalogFilter();
});

function getCategoryBadgeClass(category) {
    const normalized = (category || "").toLowerCase();
    if (normalized.includes("speed")) return "cat-speed";
    if (normalized.includes("prohibitory")) return "cat-prohibitory";
    if (normalized.includes("priority")) return "cat-priority";
    if (normalized.includes("warning")) return "cat-warning";
    if (normalized.includes("mandatory")) return "cat-mandatory";
    if (normalized.includes("end")) return "cat-end";
    return "";
}

function initUploadAndPrediction() {
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("imageInput");
    const uploadForm = document.getElementById("uploadForm");
    const previewContainer = document.getElementById("previewContainer");
    const previewImage = document.getElementById("previewImage");
    const selectedFileName = document.getElementById("selectedFileName");
    const clearSelectionBtn = document.getElementById("clearSelectionBtn");
    const predictBtn = document.getElementById("predictBtn");
    const errorAlert = document.getElementById("errorAlert");
    const errorMessage = document.getElementById("errorMessage");
    const loadingOverlay = document.getElementById("loadingOverlay");

    const emptyResultState = document.getElementById("emptyResultState");
    const resultContent = document.getElementById("resultContent");

    if (!dropZone || !fileInput || !uploadForm) {
        return;
    }

    const ALLOWED_TYPES = ["image/jpeg", "image/jpg", "image/png"];
    const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png"];
    const MAX_BYTES = 5 * 1024 * 1024;

    let currentFile = null;

    function showError(message) {
        errorMessage.textContent = message;
        errorAlert.classList.remove("d-none");
    }

    function hideError() {
        errorAlert.classList.add("d-none");
        errorMessage.textContent = "";
    }

    function validateFile(file) {
        if (!file) {
            return "Please select an image file first.";
        }
        const lowerName = file.name.toLowerCase();
        const hasValidExt = ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
        const hasValidMime = !file.type || ALLOWED_TYPES.includes(file.type.toLowerCase());

        if (!hasValidExt || !hasValidMime) {
            return "Unsupported file format. Please upload a JPG, JPEG, or PNG image.";
        }
        if (file.size > MAX_BYTES) {
            return "File exceeds the 5 MB size limit. Please choose a smaller image.";
        }
        return null;
    }

    function setSelectedFile(file) {
        hideError();
        const validationError = validateFile(file);
        if (validationError) {
            currentFile = null;
            fileInput.value = "";
            previewContainer.classList.add("d-none");
            predictBtn.disabled = true;
            showError(validationError);
            return;
        }

        currentFile = file;
        selectedFileName.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;

        const reader = new FileReader();
        reader.onload = (event) => {
            previewImage.src = event.target.result;
            previewContainer.classList.remove("d-none");
        };
        reader.readAsDataURL(file);
        predictBtn.disabled = false;
    }

    function resetSelection() {
        currentFile = null;
        fileInput.value = "";
        previewImage.src = "";
        previewContainer.classList.add("d-none");
        predictBtn.disabled = true;
        hideError();
    }

    dropZone.addEventListener("click", () => fileInput.click());

    dropZone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            fileInput.click();
        }
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files[0]) {
            setSelectedFile(e.target.files[0]);
        }
    });

    ["dragenter", "dragover"].forEach((evtName) => {
        dropZone.addEventListener(evtName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add("drag-over");
        });
    });

    ["dragleave", "drop"].forEach((evtName) => {
        dropZone.addEventListener(evtName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove("drag-over");
        });
    });

    dropZone.addEventListener("drop", (e) => {
        const droppedFiles = e.dataTransfer ? e.dataTransfer.files : null;
        if (droppedFiles && droppedFiles.length > 0) {
            setSelectedFile(droppedFiles[0]);
        }
    });

    if (clearSelectionBtn) {
        clearSelectionBtn.addEventListener("click", resetSelection);
    }

    uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        hideError();

        const fileToUpload = currentFile || (fileInput.files && fileInput.files[0]);
        const validationError = validateFile(fileToUpload);
        if (validationError) {
            showError(validationError);
            return;
        }

        const formData = new FormData();
        formData.append("image", fileToUpload);

        loadingOverlay.classList.remove("d-none");
        predictBtn.disabled = true;

        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                body: formData,
            });
            const data = await response.json();

            if (!response.ok || !data.success) {
                showError(data.error || "Prediction failed. Please try another image.");
                return;
            }

            renderPredictionResult(data.prediction, data.top_predictions || []);
        } catch (err) {
            showError("Network error while contacting the prediction server. Please try again.");
        } finally {
            loadingOverlay.classList.add("d-none");
            predictBtn.disabled = false;
        }
    });

    function renderPredictionResult(prediction, topPredictions) {
        if (!emptyResultState || !resultContent) return;

        emptyResultState.classList.add("d-none");
        resultContent.classList.remove("d-none");

        document.getElementById("resultImage").src = prediction.image_url;
        document.getElementById("resultName").textContent = prediction.name;
        document.getElementById("resultClassId").textContent = `Class ID: ${prediction.class_id}`;

        const categoryBadge = document.getElementById("resultCategory");
        categoryBadge.textContent = prediction.category;
        categoryBadge.className = `category-badge ${getCategoryBadgeClass(prediction.category)}`;

        const confidenceValue = Number(prediction.confidence).toFixed(2);
        document.getElementById("resultConfidenceText").textContent = `${confidenceValue}%`;
        const confidenceBar = document.getElementById("resultConfidenceBar");
        confidenceBar.style.width = `${Math.min(100, Math.max(0, Number(prediction.confidence)))}%`;

        document.getElementById("resultDescription").textContent = prediction.description;
        document.getElementById("resultTimestamp").textContent = prediction.timestamp;

        const topList = document.getElementById("topPredictionsList");
        topList.innerHTML = "";
        topPredictions.forEach((item, idx) => {
            const li = document.createElement("div");
            li.className = "mb-2";
            li.innerHTML = `
                <div class="d-flex justify-content-between small fw-medium mb-1">
                    <span>#${idx + 1} ${escapeHtml(item.name)}</span>
                    <span class="text-primary">${Number(item.confidence).toFixed(2)}%</span>
                </div>
                <div class="confidence-track" style="height: 7px;">
                    <div class="confidence-fill" style="width: ${Math.min(100, Number(item.confidence))}%;"></div>
                </div>
            `;
            topList.appendChild(li);
        });
    }
}

function initHistoryControls() {
    const clearBtn = document.getElementById("clearHistoryBtn");
    const historySearch = document.getElementById("historySearchInput");

    if (clearBtn) {
        clearBtn.addEventListener("click", async () => {
            const confirmed = window.confirm(
                "Are you sure you want to clear all prediction history and uploaded images?"
            );
            if (!confirmed) return;

            clearBtn.disabled = true;
            try {
                const response = await fetch("/api/history/clear", { method: "POST" });
                const data = await response.json();
                if (data.success) {
                    window.location.reload();
                } else {
                    alert(data.error || "Unable to clear history.");
                }
            } catch (_err) {
                alert("Failed to connect to the server while clearing history.");
            } finally {
                clearBtn.disabled = false;
            }
        });
    }

    if (historySearch) {
        historySearch.addEventListener("input", () => {
            const query = historySearch.value.trim().toLowerCase();
            const rows = document.querySelectorAll("#historyTableBody tr");
            rows.forEach((row) => {
                const text = row.textContent.toLowerCase();
                row.style.display = text.includes(query) ? "" : "none";
            });
        });
    }
}

function initSignCatalogFilter() {
    const searchInput = document.getElementById("signCatalogSearch");
    if (!searchInput) return;

    searchInput.addEventListener("input", () => {
        const query = searchInput.value.trim().toLowerCase();
        const rows = document.querySelectorAll("#signCatalogBody tr");
        rows.forEach((row) => {
            const text = row.textContent.toLowerCase();
            row.style.display = text.includes(query) ? "" : "none";
        });
    });
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}
