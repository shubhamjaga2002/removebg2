import { AutoModel, AutoProcessor, RawImage, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.0";

env.allowLocalModels = false;
env.useBrowserCache = true;
env.backends.onnx.wasm.numThreads = navigator.hardwareConcurrency ? Math.min(4, navigator.hardwareConcurrency) : 2;

// =========================================
// 1. DOM Elements & App State
// =========================================
const uploadSection = document.getElementById("uploadSection");
const loadingSection = document.getElementById("loadingSection");
const studioSection = document.getElementById("studioSection");

const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const uploadBtn = document.getElementById("uploadBtn");
const sampleItems = document.querySelectorAll(".sample-item");

const changePhotoBtn = document.getElementById("changePhotoBtn");
const viewCutoutBtn = document.getElementById("viewCutoutBtn");
const viewOriginalBtn = document.getElementById("viewOriginalBtn");
const imageMetaBadge = document.getElementById("imageMetaBadge");

const previewStage = document.getElementById("previewStage");
const outputCanvas = document.getElementById("outputCanvas");
const outputCtx = outputCanvas.getContext("2d", { willReadFrequently: true });
const originalPreviewImg = document.getElementById("originalPreviewImg");

const colorDots = document.querySelectorAll(".color-dot[data-bg]");
const bgColorPicker = document.getElementById("bgColorPicker");
const downloadPngBtn = document.getElementById("downloadPngBtn");
const downloadJpgBtn = document.getElementById("downloadJpgBtn");
const downloadJpegBtn = document.getElementById("downloadJpegBtn");

const themeToggleBtn = document.getElementById("themeToggleBtn");
const errorBanner = document.getElementById("errorBanner");
const errorText = document.getElementById("errorText");
const loadingTitle = document.getElementById("loadingTitle");
const loadingSubtext = document.getElementById("loadingSubtext");

// Balanced Auto Cutout Settings (Protects hair, shoulders & edges)
const AUTO_THRESHOLD = 0.42;
const AUTO_FEATHER_PX = 0.8;
const AUTO_DEFRINGE = 0.35;
const INFER_SIZE = 768;

let rmbgModel = null;
let rmbgProcessor = null;
let modelLoadPromise = null;

let sourceImage = null;
let rawMaskCanvas = null;
let currentBackdrop = "transparent";
let activeView = "cutout";

// =========================================
// 2. Fast Engine Loader (Safe WebGPU + WASM Fallback)
// =========================================
async function getFastRuntime() {
    if (navigator.gpu) {
        try {
            const adapter = await navigator.gpu.requestAdapter();
            if (adapter) {
                const hasFp16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
                return {
                    device: "webgpu",
                    dtype: hasFp16 ? "fp16" : "fp32"
                };
            }
        } catch {
            // Fall through to WASM
        }
    }
    return {
        device: "wasm",
        dtype: "q8"
    };
}

async function loadFastEngine() {
    if (rmbgModel && rmbgProcessor) return { model: rmbgModel, processor: rmbgProcessor };
    if (modelLoadPromise) return modelLoadPromise;

    modelLoadPromise = (async () => {
        try {
            const modelId = "briaai/RMBG-1.4";
            const { device, dtype } = await getFastRuntime();

            const [model, processor] = await Promise.all([
                AutoModel.from_pretrained(modelId, {
                    device,
                    dtype,
                    config: { model_type: "custom" }
                }),
                AutoProcessor.from_pretrained(modelId, {
                    config: {
                        do_normalize: true,
                        do_pad: false,
                        do_rescale: true,
                        do_resize: true,
                        image_mean: [0.5, 0.5, 0.5],
                        feature_extractor_type: "ImageFeatureExtractor",
                        image_std: [1, 1, 1],
                        resample: 2,
                        rescale_factor: 0.00392156862745098,
                        size: { width: INFER_SIZE, height: INFER_SIZE }
                    }
                })
            ]);

            rmbgModel = model;
            rmbgProcessor = processor;
            return { model, processor };
        } catch (err) {
            modelLoadPromise = null;
            throw err;
        }
    })();

    return modelLoadPromise;
}

loadFastEngine().catch(() => {});

// =========================================
// 3. Theme Toggle
// =========================================
const initialTheme = localStorage.getItem("precisioncut-theme") || "light";
applyTheme(initialTheme);

themeToggleBtn.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("precisioncut-theme", next);
});

function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    themeToggleBtn.innerHTML = theme === "dark"
        ? '<i class="fa-solid fa-sun"></i>'
        : '<i class="fa-solid fa-moon"></i>';
}

// =========================================
// 4. Upload & Instant Auto Removal
// =========================================
uploadBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
});

dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));

dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
});

fileInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) handleFile(file);
});

sampleItems.forEach((btn) => {
    btn.addEventListener("click", async () => {
        showView("loading", "Loading Sample...", "Running fast auto background removal");
        try {
            const url = btn.getAttribute("data-full");
            const res = await fetch(url);
            const blob = await res.blob();
            const file = new File([blob], "sample.jpg", { type: blob.type || "image/jpeg" });
            await handleFile(file);
        } catch {
            showError("Sample photo load nahi ho payi.");
            showView("upload");
        }
    });
});

changePhotoBtn.addEventListener("click", () => {
    fileInput.value = "";
    showView("upload");
});

function handleFile(file) {
    const allowed = ["image/jpeg", "image/png", "image/webp"];
    if (!allowed.includes(file.type)) {
        showError("Sirf JPG, PNG, ya WEBP photo select karein.");
        return;
    }
    if (file.size > 15 * 1024 * 1024) {
        showError("Photo size 15MB se kam honi chahiye.");
        return;
    }

    const reader = new FileReader();
    reader.onload = async (ev) => {
        try {
            const img = await loadImage(ev.target.result);
            sourceImage = img;
            colorDots[0].click();
            setActiveView("cutout");
            await runFastSegmentation();
            showView("studio");
            renderCutout();
        } catch (err) {
            console.error(err);
            showError(err.message || "Background remove karne mein problem aayi.");
            showView("upload");
        }
    };
    reader.readAsDataURL(file);
}

function loadImage(src) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error("Image decode nahi ho saki."));
        img.src = src;
    });
}

// =========================================
// 5. Fast Single-Pass Segmentation + Mask Cleanup
// =========================================
async function runFastSegmentation() {
    if (!sourceImage) return;
    showView("loading", "Removing Background...", "Fast neural extraction in progress");

    const { model, processor } = await loadFastEngine();
    const origW = sourceImage.naturalWidth;
    const origH = sourceImage.naturalHeight;

    const maxSide = 768;
    const scale = Math.min(1, maxSide / Math.max(origW, origH));
    const prepW = Math.max(1, Math.round(origW * scale));
    const prepH = Math.max(1, Math.round(origH * scale));

    const prepCanvas = document.createElement("canvas");
    prepCanvas.width = prepW;
    prepCanvas.height = prepH;
    prepCanvas.getContext("2d").drawImage(sourceImage, 0, 0, prepW, prepH);

    const rawImg = await RawImage.fromURL(prepCanvas.toDataURL("image/jpeg", 0.9));
    const { pixel_values } = await processor(rawImg);
    const { output } = await model({ input: pixel_values });

    const maskTensor = output[0].mul(255).to("uint8").squeeze();
    const maskRaw = new RawImage(maskTensor.data, maskTensor.dims[1], maskTensor.dims[0], 1);
    const maskSmall = maskRaw.toCanvas();

    cleanSubjectMask(maskSmall, 0.42);

    const finalMask = document.createElement("canvas");
    finalMask.width = origW;
    finalMask.height = origH;
    const fCtx = finalMask.getContext("2d");
    fCtx.imageSmoothingEnabled = true;
    fCtx.imageSmoothingQuality = "high";
    fCtx.drawImage(maskSmall, 0, 0, origW, origH);

    rawMaskCanvas = finalMask;
}

function cleanSubjectMask(maskCanvas, cutoff) {
    const w = maskCanvas.width;
    const h = maskCanvas.height;
    const ctx = maskCanvas.getContext("2d", { willReadFrequently: true });
    const imgData = ctx.getImageData(0, 0, w, h);
    const data = imgData.data;

    const total = w * h;
    const fg = new Uint8Array(total);
    const threshByte = Math.round(cutoff * 255);

    for (let i = 0, p = 0; i < total; i++, p += 4) {
        fg[i] = data[p] >= threshByte ? 1 : 0;
    }

    const visitedFg = new Uint8Array(total);
    const fgComps = [];
    const queue = new Int32Array(total);

    for (let start = 0; start < total; start++) {
        if (!fg[start] || visitedFg[start]) continue;
        let head = 0;
        let tail = 0;
        queue[tail++] = start;
        visitedFg[start] = 1;
        const pixels = [];

        while (head < tail) {
            const idx = queue[head++];
            pixels.push(idx);
            const x = idx % w;
            const y = (idx - x) / w;

            if (x > 0 && fg[idx - 1] && !visitedFg[idx - 1]) { visitedFg[idx - 1] = 1; queue[tail++] = idx - 1; }
            if (x < w - 1 && fg[idx + 1] && !visitedFg[idx + 1]) { visitedFg[idx + 1] = 1; queue[tail++] = idx + 1; }
            if (y > 0 && fg[idx - w] && !visitedFg[idx - w]) { visitedFg[idx - w] = 1; queue[tail++] = idx - w; }
            if (y < h - 1 && fg[idx + w] && !visitedFg[idx + w]) { visitedFg[idx + w] = 1; queue[tail++] = idx + w; }
        }
        fgComps.push(pixels);
    }

    if (fgComps.length > 0) {
        fgComps.sort((a, b) => b.length - a.length);
        const mainLen = fgComps[0].length;
        const keepMin = Math.max(80, Math.round(mainLen * 0.015));
        const cleanFg = new Uint8Array(total);

        for (let i = 0; i < fgComps[0].length; i++) cleanFg[fgComps[0][i]] = 1;
        for (let c = 1; c < fgComps.length; c++) {
            if (fgComps[c].length >= keepMin) {
                for (let i = 0; i < fgComps[c].length; i++) cleanFg[fgComps[c][i]] = 1;
            }
        }

        const outsideBg = new Uint8Array(total);
        let qHead = 0;
        let qTail = 0;

        for (let x = 0; x < w; x++) {
            const top = x;
            const bot = (h - 1) * w + x;
            if (!cleanFg[top] && !outsideBg[top]) { outsideBg[top] = 1; queue[qTail++] = top; }
            if (!cleanFg[bot] && !outsideBg[bot]) { outsideBg[bot] = 1; queue[qTail++] = bot; }
        }
        for (let y = 0; y < h; y++) {
            const left = y * w;
            const right = y * w + (w - 1);
            if (!cleanFg[left] && !outsideBg[left]) { outsideBg[left] = 1; queue[qTail++] = left; }
            if (!cleanFg[right] && !outsideBg[right]) { outsideBg[right] = 1; queue[qTail++] = right; }
        }

        while (qHead < qTail) {
            const idx = queue[qHead++];
            const x = idx % w;
            const y = (idx - x) / w;

            if (x > 0 && !cleanFg[idx - 1] && !outsideBg[idx - 1]) { outsideBg[idx - 1] = 1; queue[qTail++] = idx - 1; }
            if (x < w - 1 && !cleanFg[idx + 1] && !outsideBg[idx + 1]) { outsideBg[idx + 1] = 1; queue[qTail++] = idx + 1; }
            if (y > 0 && !cleanFg[idx - w] && !outsideBg[idx - w]) { outsideBg[idx - w] = 1; queue[qTail++] = idx - w; }
            if (y < h - 1 && !cleanFg[idx + w] && !outsideBg[idx + w]) { outsideBg[idx + w] = 1; queue[qTail++] = idx + w; }
        }

        for (let i = 0, p = 0; i < total; i++, p += 4) {
            if (outsideBg[i]) {
                data[p] = 0;
                data[p + 1] = 0;
                data[p + 2] = 0;
            } else if (!cleanFg[i]) {
                data[p] = 255;
                data[p + 1] = 255;
                data[p + 2] = 255;
            }
        }
        ctx.putImageData(imgData, 0, 0);
    }
}

// =========================================
// 6. Auto Cutout Render, Backdrop & Export
// =========================================
function buildCutoutCanvas(bgOverride = null) {
    if (!sourceImage || !rawMaskCanvas) return null;

    const maxDim = 2000;
    let w = sourceImage.naturalWidth;
    let h = sourceImage.naturalHeight;
    if (w > maxDim || h > maxDim) {
        const scale = Math.min(maxDim / w, maxDim / h);
        w = Math.round(w * scale);
        h = Math.round(h * scale);
    }

    const maskWork = document.createElement("canvas");
    maskWork.width = w;
    maskWork.height = h;
    const mCtx = maskWork.getContext("2d", { willReadFrequently: true });
    mCtx.imageSmoothingEnabled = true;
    mCtx.imageSmoothingQuality = "high";
    mCtx.filter = `blur(${AUTO_FEATHER_PX}px)`;
    mCtx.drawImage(rawMaskCanvas, 0, 0, w, h);
    mCtx.filter = "none";

    const mImg = mCtx.getImageData(0, 0, w, h);
    const mData = mImg.data;
    const lowCut = Math.max(0.02, AUTO_THRESHOLD - 0.16);
    const highCut = Math.min(0.98, AUTO_THRESHOLD + 0.14);

    for (let i = 0; i < mData.length; i += 4) {
        const prob = mData[i] / 255;
        let alpha = 0;
        if (prob <= lowCut) {
            alpha = 0;
        } else if (prob >= highCut) {
            alpha = 255;
        } else {
            const t = (prob - lowCut) / (highCut - lowCut);
            alpha = Math.round(t * t * (3 - 2 * t) * 255);
        }
        mData[i] = 255;
        mData[i + 1] = 255;
        mData[i + 2] = 255;
        mData[i + 3] = alpha;
    }
    mCtx.putImageData(mImg, 0, 0);

    const subjectCanvas = document.createElement("canvas");
    subjectCanvas.width = w;
    subjectCanvas.height = h;
    const sCtx = subjectCanvas.getContext("2d", { willReadFrequently: true });
    sCtx.drawImage(sourceImage, 0, 0, w, h);
    sCtx.globalCompositeOperation = "destination-in";
    sCtx.drawImage(maskWork, 0, 0);
    sCtx.globalCompositeOperation = "source-over";

    const sImg = sCtx.getImageData(0, 0, w, h);
    const px = sImg.data;
    for (let i = 0; i < px.length; i += 4) {
        const a = px[i + 3];
        if (a > 0 && a < 235) {
            const edgeRatio = (235 - a) / 235;
            const trim = 1 - AUTO_DEFRINGE * edgeRatio * 0.45;
            px[i + 3] = Math.max(0, Math.min(255, Math.round(a * trim)));
        }
    }
    sCtx.putImageData(sImg, 0, 0);

    const finalCanvas = document.createElement("canvas");
    finalCanvas.width = w;
    finalCanvas.height = h;
    const outCtx = finalCanvas.getContext("2d");

    if (bgOverride && bgOverride !== "transparent") {
        outCtx.fillStyle = bgOverride;
        outCtx.fillRect(0, 0, w, h);
    }

    outCtx.drawImage(subjectCanvas, 0, 0);
    return finalCanvas;
}

function renderCutout() {
    const cutout = buildCutoutCanvas(null);
    if (!cutout) return;

    outputCanvas.width = cutout.width;
    outputCanvas.height = cutout.height;
    outputCtx.clearRect(0, 0, cutout.width, cutout.height);
    outputCtx.drawImage(cutout, 0, 0);

    imageMetaBadge.textContent = `${cutout.width} × ${cutout.height} px`;
    if (sourceImage) {
        originalPreviewImg.src = sourceImage.src;
    }
}

viewCutoutBtn.addEventListener("click", () => setActiveView("cutout"));
viewOriginalBtn.addEventListener("click", () => setActiveView("original"));

function setActiveView(mode) {
    activeView = mode;
    viewCutoutBtn.classList.toggle("active", mode === "cutout");
    viewOriginalBtn.classList.toggle("active", mode === "original");
    outputCanvas.classList.toggle("hidden", mode !== "cutout");
    originalPreviewImg.classList.toggle("hidden", mode !== "original");
}

colorDots.forEach((dot) => {
    dot.addEventListener("click", () => {
        colorDots.forEach((d) => d.classList.remove("active"));
        dot.classList.add("active");
        setBackdrop(dot.getAttribute("data-bg"));
    });
});

bgColorPicker.addEventListener("input", (e) => {
    colorDots.forEach((d) => d.classList.remove("active"));
    setBackdrop(e.target.value);
});

function setBackdrop(color) {
    currentBackdrop = color;
    if (color === "transparent") {
        previewStage.classList.add("checkerboard");
        previewStage.style.backgroundColor = "";
    } else {
        previewStage.classList.remove("checkerboard");
        previewStage.style.backgroundColor = color;
    }
}

function exportCutout(ext) {
    if (!sourceImage || !rawMaskCanvas) return;
    const isLossy = ext === "jpg" || ext === "jpeg";
    const bgToUse = currentBackdrop !== "transparent"
        ? currentBackdrop
        : (isLossy ? "#ffffff" : "transparent");

    const exported = buildCutoutCanvas(bgToUse);
    if (!exported) return;

    const mime = ext === "png" ? "image/png" : "image/jpeg";
    const quality = ext === "png" ? undefined : 0.92;

    const link = document.createElement("a");
    link.download = `precisioncut-${Date.now()}.${ext}`;
    link.href = exported.toDataURL(mime, quality);
    link.click();
}

downloadPngBtn.addEventListener("click", () => exportCutout("png"));
downloadJpgBtn.addEventListener("click", () => exportCutout("jpg"));
downloadJpegBtn.addEventListener("click", () => exportCutout("jpeg"));

// =========================================
// 7. View & Toast Helpers
// =========================================
function showView(viewName, title = "", subtext = "") {
    uploadSection.classList.add("hidden");
    loadingSection.classList.add("hidden");
    studioSection.classList.add("hidden");

    if (viewName === "upload") uploadSection.classList.remove("hidden");
    if (viewName === "loading") {
        if (title) loadingTitle.textContent = title;
        if (subtext) loadingSubtext.textContent = subtext;
        loadingSection.classList.remove("hidden");
    }
    if (viewName === "studio") studioSection.classList.remove("hidden");
}

function showError(msg) {
    errorText.textContent = msg;
    errorBanner.classList.remove("hidden");
    setTimeout(() => {
        errorBanner.classList.add("hidden");
    }, 4500);
}