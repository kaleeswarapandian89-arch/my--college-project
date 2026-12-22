(() => {
    const form = document.getElementById("analysis-form");
    const mediaInput = document.getElementById("media");
    const modalityInput = document.getElementById("modality");
    const dropZone = document.getElementById("drop-zone");
    const previewList = document.getElementById("preview-list");
    const clientError = document.getElementById("client-error");
    const formatHint = document.getElementById("format-hint");
    const analyzeButton = document.getElementById("analyze-button");
    const submitStatus = document.getElementById("submit-status");
    const allowedTypes = JSON.parse(
        document.getElementById("allowed-types").textContent
    );
    const serverHistory = JSON.parse(
        document.getElementById("history-data").textContent
    );
    const maxFiles = Number(mediaInput.dataset.maxFiles);
    const maxBytes = Number(mediaInput.dataset.maxBytes);
    const historyKey = "deepguard-session-reports-v1";
    let previewUrls = [];

    function formatBytes(bytes) {
        if (bytes < 1024) {
            return `${bytes} B`;
        }
        if (bytes < 1024 * 1024) {
            return `${Math.max(1, Math.round(bytes / 1024))} KB`;
        }
        return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    }

    function filesAreValid(files) {
        if (files.length > maxFiles) {
            return `Choose no more than ${maxFiles} files per batch.`;
        }
        const totalBytes = files.reduce((total, file) => total + file.size, 0);
        if (totalBytes > maxBytes) {
            return "The combined upload must be no larger than 100 MiB.";
        }
        const accepted = allowedTypes[modalityInput.value] || [];
        const unsupported = files.find((file) => {
            const extension = file.name.includes(".")
                ? `.${file.name.split(".").pop().toLowerCase()}`
                : "";
            return !accepted.includes(extension);
        });
        if (unsupported) {
            return `${unsupported.name} is not a supported ${modalityInput.value} file.`;
        }
        return "";
    }

    function updateValidation() {
        const files = Array.from(mediaInput.files || []);
        const message = filesAreValid(files);
        clientError.textContent = message;
        clientError.hidden = !message;
        analyzeButton.disabled = files.length === 0 || Boolean(message);
        return !message && files.length > 0;
    }

    function historyDecision(entry) {
        const modality = String(entry.modality || "").toLowerCase();
        const title = String(entry.title || "").toLowerCase();
        const mediaType = {
            image: "IMAGE",
            audio: "AUDIO",
            video: "VIDEO",
        };
        const type = mediaType[modality];
        if (!type) {
            return entry.title;
        }

        if (modality === "video" && !entry.stall_agreement) {
            return "UNVERIFIED VIDEO";
        }

        if (
            title === "real" ||
            title === `real ${modality}` ||
            title === `likely real ${modality}` ||
            title === "more consistent with real"
        ) {
            return `REAL ${type}`;
        }
        if (
            title === "fake" ||
            title.includes("ai-generated") ||
            title === "potentially manipulated"
        ) {
            return `AI-GENERATED ${type}`;
        }
        if (modality === "video" && title === "inconclusive") {
            return Number(entry.fake_score) > 50
                ? "AI-GENERATED VIDEO"
                : "REAL VIDEO";
        }
        return entry.title;
    }

    function renderPreviews() {
        previewUrls.forEach((url) => URL.revokeObjectURL(url));
        previewUrls = [];
        previewList.replaceChildren();

        const files = Array.from(mediaInput.files || []);
        files.slice(0, maxFiles).forEach((file) => {
            const card = document.createElement("div");
            card.className = "preview-card";
            const url = URL.createObjectURL(file);
            previewUrls.push(url);

            if (file.type.startsWith("image/")) {
                const preview = document.createElement("img");
                preview.className = "preview-media";
                preview.src = url;
                preview.alt = `Preview of ${file.name}`;
                card.appendChild(preview);
            } else if (file.type.startsWith("audio/")) {
                const preview = document.createElement("audio");
                preview.className = "preview-media";
                preview.src = url;
                preview.controls = true;
                preview.setAttribute("aria-label", `Preview ${file.name}`);
                card.appendChild(preview);
            } else if (file.type.startsWith("video/")) {
                const preview = document.createElement("video");
                preview.className = "preview-media";
                preview.src = url;
                preview.controls = true;
                preview.muted = true;
                preview.setAttribute("aria-label", `Preview ${file.name}`);
                card.appendChild(preview);
            } else {
                const icon = document.createElement("span");
                icon.className = "preview-file-icon";
                icon.setAttribute("aria-hidden", "true");
                icon.textContent = "◇";
                card.appendChild(icon);
            }

            const name = document.createElement("span");
            name.className = "preview-name";
            name.textContent = file.name;
            const size = document.createElement("span");
            size.className = "preview-size";
            size.textContent = formatBytes(file.size);
            card.append(name, size);
            previewList.appendChild(card);
        });

        if (files.length > maxFiles) {
            const more = document.createElement("p");
            more.className = "help-text";
            more.textContent = `${files.length - maxFiles} additional file(s) not previewed.`;
            previewList.appendChild(more);
        }

        if (files.length > 0) {
            formatHint.textContent = `${files.length} file(s) selected · ${formatBytes(
                files.reduce((total, file) => total + file.size, 0)
            )}`;
        } else {
            formatHint.textContent = `Supported: ${allowedTypes[modalityInput.value].join(", ")}`;
        }
        updateValidation();
    }

    function renderHistory(entries) {
        const list = document.getElementById("history-list");
        const empty = document.getElementById("history-empty");
        list.replaceChildren();
        empty.hidden = entries.length > 0;

        entries.forEach((entry) => {
            const row = document.createElement("div");
            row.className = "history-item";
            const main = document.createElement("div");
            main.className = "history-item-main";
            const filename = document.createElement("strong");
            filename.textContent = entry.filename;
            const details = document.createElement("span");
            details.textContent = `${entry.modality} · ${historyDecision(entry)}`;
            const score = document.createElement("span");
            score.className = "history-score";
            score.textContent = `${entry.fake_score}% fake signal`;
            main.append(filename, details);
            row.append(main, score);
            list.appendChild(row);
        });
    }

    function loadHistory() {
        let previous = [];
        try {
            const saved = sessionStorage.getItem(historyKey);
            previous = saved ? JSON.parse(saved) : [];
            if (!Array.isArray(previous)) {
                previous = [];
            }
        } catch (_error) {
            document.getElementById("history-message").textContent =
                "Browser session storage is unavailable; reports will not be kept.";
        }

        const current = serverHistory.map((entry) => ({
            ...entry,
            timestamp: new Date().toISOString(),
        }));
        const currentIds = new Set(current.map((entry) => entry.id));
        const entries = [...current, ...previous.filter((entry) => !currentIds.has(entry.id))]
            .slice(0, 10);

        try {
            sessionStorage.setItem(historyKey, JSON.stringify(entries));
        } catch (_error) {
            document.getElementById("history-message").textContent =
                "Browser session storage is unavailable; reports will not be kept.";
        }
        renderHistory(entries);
    }

    mediaInput.addEventListener("change", renderPreviews);
    modalityInput.addEventListener("change", () => {
        mediaInput.accept = allowedTypes[modalityInput.value].join(",");
        renderPreviews();
    });

    ["dragenter", "dragover"].forEach((eventName) => {
        dropZone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropZone.classList.add("is-dragging");
        });
    });
    ["dragleave", "drop"].forEach((eventName) => {
        dropZone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropZone.classList.remove("is-dragging");
        });
    });
    dropZone.addEventListener("drop", (event) => {
        if (event.dataTransfer && event.dataTransfer.files) {
            mediaInput.files = event.dataTransfer.files;
            renderPreviews();
        }
    });

    form.addEventListener("submit", (event) => {
        if (!updateValidation()) {
            event.preventDefault();
            return;
        }
        analyzeButton.disabled = true;
        analyzeButton.querySelector("span").textContent = "Analyzing batch…";
        submitStatus.textContent = "Files are processed one at a time.";
    });

    document.getElementById("clear-history").addEventListener("click", () => {
        try {
            sessionStorage.removeItem(historyKey);
            renderHistory([]);
            document.getElementById("history-message").textContent =
                "This tab's report history has been cleared.";
        } catch (_error) {
            document.getElementById("history-message").textContent =
                "Could not clear browser session storage.";
        }
    });

    formatHint.textContent = `Supported: ${allowedTypes[modalityInput.value].join(", ")}`;
    updateValidation();
    loadHistory();
})();
