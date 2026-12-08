// Blur Studio — Main UI controller (on-page settings + per-image gallery sliders)

import * as api from './api.js';
import { createReviewModal } from './modal.js';

const fileInput = document.getElementById('file-input');
const btnAddImages = document.getElementById('btn-add-images');
const btnAddMore = document.getElementById('btn-add-more');
const btnClearAll = document.getElementById('btn-clear-all');
const dropZone = document.getElementById('drop-zone');
const dragOverlay = document.getElementById('drag-overlay');

const gallerySection = document.getElementById('gallery-section');
const gallerySummary = document.getElementById('gallery-summary');
const galleryGrid = document.getElementById('gallery-grid');

const outputDirInput = document.getElementById('output-dir-input');
const btnChooseFolder = document.getElementById('btn-choose-folder');
const btnSaveAll = document.getElementById('btn-save-all');

const modelStatusPill = document.getElementById('model-status-pill');
const modelStatusText = document.getElementById('model-status-text');
const toastContainer = document.getElementById('toast-container');

// Settings controls
const settingsBody = document.getElementById('settings-body');
const btnToggleSettings = document.getElementById('btn-toggle-settings');
const btnResetSettings = document.getElementById('btn-reset-settings');
const settingsClasses = document.getElementById('settings-classes');
const setModelMode = document.getElementById('set-model-mode');
const btnLoad640m = document.getElementById('btn-load-640m');
const setPelvisSafety = document.getElementById('set-pelvis-safety');
const setChestSpan = document.getElementById('set-chest-span');
const setSuppressMale = document.getElementById('set-suppress-male');
const setSuppressLimb = document.getElementById('set-suppress-limb');
const setUseSegmentation = document.getElementById('set-use-segmentation');
const setGenitalCutoff = document.getElementById('set-genital-cutoff');
const valGenitalCutoff = document.getElementById('val-genital-cutoff');
const setDefaultSensitivity = document.getElementById('set-default-sensitivity');
const valDefaultSensitivity = document.getElementById('val-default-sensitivity');
const setBlurExpand = document.getElementById('set-blur-expand');
const valBlurExpand = document.getElementById('val-blur-expand');
const setPixelBlocks = document.getElementById('set-pixel-blocks');
const valPixelBlocks = document.getElementById('val-pixel-blocks');

let images = [];
let dragCounter = 0;
let model640Available = false;
let poseAvailable = false;
let segAvailable = false;

function sensitivityToThreshold(pct) {
    const clamped = Math.max(0, Math.min(100, Number(pct)));
    return 0.60 - (clamped / 100) * (0.60 - 0.05);
}

function showToast(message, { type = 'info', folderPath = null, duration = 4500 } = {}) {
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;

    const text = document.createElement('span');
    text.textContent = message;
    toast.appendChild(text);

    if (folderPath) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'btn btn-secondary btn-sm';
        btn.textContent = 'Open folder';
        btn.addEventListener('click', () => {
            api.openFolder(folderPath).catch((err) => showToast(err.message, { type: 'error' }));
        });
        toast.appendChild(btn);
    }

    toastContainer.appendChild(toast);
    setTimeout(() => {
        toast.remove();
    }, duration);
}

function updateButtons() {
    const hasImages = images.length > 0;
    const hasOutputDir = Boolean(outputDirInput.value.trim());
    dropZone.hidden = hasImages;
    gallerySection.hidden = !hasImages;
    btnClearAll.hidden = !hasImages;
    btnSaveAll.disabled = !hasImages || !hasOutputDir;
}

function renderSummary() {
    const total = images.length;
    const noDet = images.filter((i) => i.no_detections).length;
    const check = images.filter((i) => i.needs_check).length;
    const parts = [`${total} ${total === 1 ? 'photo' : 'photos'}`];
    if (noDet > 0) parts.push(`${noDet} no detections`);
    if (check > 0) parts.push(`${check} need check`);
    gallerySummary.textContent = parts.join(' · ');
}

function updateStatusPill(modelMode) {
    const base = modelMode === '640m' && model640Available ? 'NudeNet 640m' : (modelMode === '320n_fast' ? 'NudeNet 320n Fast' : 'NudeNet 320n HQ');
    const extras = [];
    if (poseAvailable) extras.push('Pose');
    if (segAvailable) extras.push('Seg');
    modelStatusText.textContent = extras.length ? `Offline · ${base} + ${extras.join(' + ')}` : `Offline · ${base}`;
}

function applySettingsToDom(cfg) {
    if (!cfg) return;
    const opt640 = setModelMode.querySelector('option[value="640m"]');
    if (opt640) {
        opt640.disabled = !model640Available;
        opt640.textContent = model640Available
            ? 'NudeNet 640m · High Accuracy'
            : 'NudeNet 640m · High Accuracy (load .onnx first)';
    }
    if (cfg.model_mode) {
        setModelMode.value = cfg.model_mode;
        updateStatusPill(cfg.model_mode);
    }

    const enabledSet = new Set(cfg.enabled_classes || []);
    for (const cb of settingsClasses.querySelectorAll('input[type="checkbox"]')) {
        cb.checked = enabledSet.has(cb.value);
    }
    setPelvisSafety.checked = Boolean(cfg.pelvis_safety_net);
    setChestSpan.checked = Boolean(cfg.chest_span);
    setSuppressMale.checked = Boolean(cfg.suppress_male_chest);
    setSuppressLimb.checked = Boolean(cfg.suppress_limb_fp ?? true);
    setUseSegmentation.checked = Boolean(cfg.use_person_segmentation ?? true);

    const cutoff = Number(cfg.genital_ok_score ?? 0.35);
    setGenitalCutoff.value = cutoff.toFixed(2);
    valGenitalCutoff.textContent = cutoff.toFixed(2);

    const defSens = Number(cfg.default_sensitivity ?? 73);
    const defThr = Number(cfg.default_threshold ?? 0.20);
    setDefaultSensitivity.value = String(defSens);
    valDefaultSensitivity.textContent = `${defSens}% (${defThr.toFixed(2)})`;

    const expPct = Math.round(Number(cfg.blur_expand_ratio ?? 0.30) * 100);
    setBlurExpand.value = String(expPct);
    valBlurExpand.textContent = `${expPct}%`;

    const blocks = Number(cfg.blur_pixel_blocks ?? 6);
    setPixelBlocks.value = String(blocks);
    valPixelBlocks.textContent = String(blocks);
}

function collectSettingsFromDom() {
    const enabledClasses = [];
    for (const cb of settingsClasses.querySelectorAll('input[type="checkbox"]')) {
        if (cb.checked) enabledClasses.push(cb.value);
    }
    return {
        model_mode: setModelMode.value,
        enabled_classes: enabledClasses,
        pelvis_safety_net: setPelvisSafety.checked,
        chest_span: setChestSpan.checked,
        suppress_male_chest: setSuppressMale.checked,
        suppress_limb_fp: setSuppressLimb.checked,
        use_person_segmentation: setUseSegmentation.checked,
        genital_ok_score: Number(setGenitalCutoff.value),
        default_sensitivity: Number(setDefaultSensitivity.value),
        blur_expand_ratio: Number(setBlurExpand.value) / 100,
        blur_pixel_blocks: Number(setPixelBlocks.value),
    };
}

async function commitSettings(patch = null) {
    try {
        if (patch?.model_mode || (!patch && setModelMode.value)) {
            // Inform user when switching models on loaded photos
            if (images.length > 0 && patch?.model_mode) {
                showToast(`Re-running detection with ${patch.model_mode}...`);
            }
        }
        const res = await api.updateSettings(patch || collectSettingsFromDom());
        applySettingsToDom(res.settings);
        if (Array.isArray(res.images)) {
            images = res.images;
            renderGallery();
            modal.refresh();
        }
    } catch (err) {
        showToast(err.message, { type: 'error' });
    }
}

function createCard(rec) {
    const card = document.createElement('article');
    card.className = 'image-card' + (rec.no_detections ? ' no-detections' : '');
    card.dataset.id = rec.id;

    const thumbWrap = document.createElement('div');
    thumbWrap.className = 'card-thumb-wrap';
    thumbWrap.addEventListener('click', () => modal.open(rec.id));

    const img = document.createElement('img');
    img.src = rec.thumb_url;
    img.alt = rec.filename;
    img.loading = 'lazy';
    thumbWrap.appendChild(img);

    const badges = document.createElement('div');
    badges.className = 'card-badges';
    if (rec.no_detections) {
        const b = document.createElement('span');
        b.className = 'badge badge-danger';
        b.textContent = '0 blurred · None';
        badges.appendChild(b);
    } else {
        const b = document.createElement('span');
        b.className = 'badge badge-ok';
        b.textContent = `${rec.blurred_count} blurred`;
        badges.appendChild(b);
    }
    if (rec.needs_check) {
        const w = document.createElement('span');
        w.className = 'badge badge-warning';
        w.textContent = 'Check';
        badges.appendChild(w);
    }
    if (rec.safety_count > 0) {
        const s = document.createElement('span');
        s.className = 'badge badge-info';
        s.textContent = 'Safety net';
        s.title = Array.isArray(rec.qc_flags) ? rec.qc_flags.join(', ') : '';
        badges.appendChild(s);
    }
    if (Array.isArray(rec.qc_flags) && rec.qc_flags.includes('exposed_without_person')) {
        const u = document.createElement('span');
        u.className = 'badge badge-warning';
        u.textContent = 'No person';
        badges.appendChild(u);
    }
    thumbWrap.appendChild(badges);

    const body = document.createElement('div');
    body.className = 'card-body';

    const title = document.createElement('div');
    title.className = 'card-filename';
    title.title = rec.filename;
    title.textContent = rec.filename;

    const meta = document.createElement('div');
    meta.className = 'card-meta';
    const dims = document.createElement('span');
    dims.textContent = `${rec.width}×${rec.height}`;
    const sensInfo = document.createElement('span');
    const safetyTxt = rec.safety_count > 0 ? ` +${rec.safety_count} safety` : '';
    sensInfo.textContent = `${rec.blurred_count}/${rec.total_candidates}${safetyTxt}`;
    meta.append(dims, sensInfo);

    // Per-photo sensitivity slider directly on the gallery card
    const sliderRow = document.createElement('div');
    sliderRow.className = 'card-slider-row';

    const sliderLabel = document.createElement('div');
    sliderLabel.className = 'card-slider-label';
    const labelText = document.createElement('span');
    labelText.textContent = 'Sensitivity';
    const valSpan = document.createElement('span');
    valSpan.className = 'card-sens-val';
    valSpan.textContent = `${rec.sensitivity}% (${Number(rec.threshold).toFixed(2)})`;
    sliderLabel.append(labelText, valSpan);

    const cardSlider = document.createElement('input');
    cardSlider.type = 'range';
    cardSlider.className = 'card-sensitivity-slider';
    cardSlider.min = '0';
    cardSlider.max = '100';
    cardSlider.step = '1';
    cardSlider.value = String(rec.sensitivity);
    cardSlider.setAttribute('aria-label', `Sensitivity for ${rec.filename}`);

    cardSlider.addEventListener('input', () => {
        const pct = Number(cardSlider.value);
        valSpan.textContent = `${pct}% (${sensitivityToThreshold(pct).toFixed(2)})`;
    });
    cardSlider.addEventListener('change', async () => {
        const pct = Number(cardSlider.value);
        valSpan.textContent = 'Updating...';
        try {
            const res = await api.updateSensitivity(rec.id, pct);
            const updated = res.image;
            const idx = images.findIndex((item) => item.id === rec.id);
            if (idx !== -1) {
                images[idx] = updated;
                const freshCard = createCard(updated);
                card.replaceWith(freshCard);
                renderSummary();
                modal.refresh();
            }
        } catch (err) {
            showToast(err.message, { type: 'error' });
            valSpan.textContent = `${rec.sensitivity}% (${Number(rec.threshold).toFixed(2)})`;
        }
    });

    sliderRow.append(sliderLabel, cardSlider);

    const actions = document.createElement('div');
    actions.className = 'card-actions';

    const saveBtn = document.createElement('button');
    saveBtn.type = 'button';
    saveBtn.className = 'btn btn-secondary btn-sm';
    saveBtn.textContent = 'Save';
    saveBtn.addEventListener('click', () => handleSave(rec.id));

    const removeBtn = document.createElement('button');
    removeBtn.type = 'button';
    removeBtn.className = 'btn btn-ghost btn-sm';
    removeBtn.textContent = 'Remove';
    removeBtn.addEventListener('click', () => handleRemove(rec.id));

    actions.append(saveBtn, removeBtn);
    body.append(title, meta, sliderRow, actions);
    card.append(thumbWrap, body);
    return card;
}

function renderGallery() {
    galleryGrid.replaceChildren();
    for (const rec of images) {
        galleryGrid.appendChild(createCard(rec));
    }
    renderSummary();
    updateButtons();
}

function buildUploadBatches(files, maxBatchBytes = 128 * 1024 * 1024) {
    const batches = [];
    let current = [];
    let currentBytes = 0;
    for (const file of files) {
        const size = file.size || 0;
        if (current.length > 0 && currentBytes + size > maxBatchBytes) {
            batches.push(current);
            current = [];
            currentBytes = 0;
        }
        current.push(file);
        currentBytes += size;
    }
    if (current.length > 0) {
        batches.push(current);
    }
    return batches;
}

async function handleFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;
    showToast(`Processing ${files.length} ${files.length === 1 ? 'photo' : 'photos'} locally...`);
    let processedCount = 0;
    try {
        for (const batch of buildUploadBatches(files)) {
            const res = await api.uploadFiles(batch);
            if (Array.isArray(res.images) && res.images.length > 0) {
                images.push(...res.images);
                processedCount += res.images.length;
                renderGallery();
            }
            if (Array.isArray(res.errors) && res.errors.length > 0) {
                for (const err of res.errors) {
                    showToast(`${err.filename}: ${err.error}`, { type: 'error' });
                }
            }
        }
        if (processedCount > 0) {
            showToast(`Processed ${processedCount} ${processedCount === 1 ? 'photo' : 'photos'}.`, { type: 'success' });
        }
    } catch (err) {
        showToast(err.message, { type: 'error' });
    } finally {
        fileInput.value = '';
    }
}

async function handleRemove(imageId) {
    try {
        await api.deleteImage(imageId);
        images = images.filter((i) => i.id !== imageId);
        renderGallery();
    } catch (err) {
        showToast(err.message, { type: 'error' });
    }
}

async function handleSave(imageId = null) {
    const outDir = outputDirInput.value.trim();
    if (!outDir) {
        showToast('Please choose an output folder first.', { type: 'error' });
        return;
    }
    try {
        const res = await api.saveImages(outDir, imageId);
        const count = res.count || 0;
        const msg = count === 1 && res.saved?.[0]
            ? `Saved ${res.saved[0].output_name}`
            : `Saved ${count} blurred photos`;
        showToast(msg, { type: 'success', folderPath: res.output_dir });
    } catch (err) {
        showToast(err.message, { type: 'error' });
    }
}

const modal = createReviewModal({
    getImages: () => images,
    onSensitivityCommit: async (imageId, sensitivity) => {
        try {
            const res = await api.updateSensitivity(imageId, sensitivity);
            const updated = res.image;
            const idx = images.findIndex((i) => i.id === imageId);
            if (idx !== -1) {
                images[idx] = updated;
                renderGallery();
            }
            return updated;
        } catch (err) {
            showToast(err.message, { type: 'error' });
            throw err;
        }
    },
    onRegionAction: async (imageId, payload) => {
        try {
            const res = await api.updateRegions(imageId, payload);
            const updated = res.image;
            const idx = images.findIndex((i) => i.id === imageId);
            if (idx !== -1) {
                images[idx] = updated;
                renderGallery();
                modal.refresh();
            }
            return updated;
        } catch (err) {
            showToast(err.message, { type: 'error' });
        }
    },
    onSaveSingle: (imageId) => handleSave(imageId),
});

// Settings panel listeners
btnToggleSettings.addEventListener('click', () => {
    const nextHidden = !settingsBody.hidden;
    settingsBody.hidden = nextHidden;
    btnToggleSettings.textContent = nextHidden ? 'Show' : 'Hide';
    btnToggleSettings.setAttribute('aria-expanded', String(!nextHidden));
});

btnResetSettings.addEventListener('click', () => commitSettings({ reset: true }));

setModelMode.addEventListener('change', () => commitSettings({ model_mode: setModelMode.value }));
btnLoad640m.addEventListener('click', async () => {
    try {
        const res = await api.loadExternalModel();
        if (res.success) {
            model640Available = true;
            applySettingsToDom(res.settings);
            if (Array.isArray(res.images)) {
                images = res.images;
                renderGallery();
                modal.refresh();
            }
            showToast('Loaded NudeNet 640m.onnx model.', { type: 'success' });
        }
    } catch (err) {
        showToast(err.message, { type: 'error' });
    }
});

for (const cb of settingsClasses.querySelectorAll('input[type="checkbox"]')) {
    cb.addEventListener('change', () => commitSettings());
}
setPelvisSafety.addEventListener('change', () => commitSettings());
setChestSpan.addEventListener('change', () => commitSettings());
setSuppressMale.addEventListener('change', () => commitSettings());
setSuppressLimb.addEventListener('change', () => commitSettings());
setUseSegmentation.addEventListener('change', () => commitSettings());

setGenitalCutoff.addEventListener('input', () => {
    valGenitalCutoff.textContent = Number(setGenitalCutoff.value).toFixed(2);
});
setGenitalCutoff.addEventListener('change', () => commitSettings());

setDefaultSensitivity.addEventListener('input', () => {
    const pct = Number(setDefaultSensitivity.value);
    valDefaultSensitivity.textContent = `${pct}% (${sensitivityToThreshold(pct).toFixed(2)})`;
});
setDefaultSensitivity.addEventListener('change', () => commitSettings());

setBlurExpand.addEventListener('input', () => {
    valBlurExpand.textContent = `${setBlurExpand.value}%`;
});
setBlurExpand.addEventListener('change', () => commitSettings());

setPixelBlocks.addEventListener('input', () => {
    valPixelBlocks.textContent = String(setPixelBlocks.value);
});
setPixelBlocks.addEventListener('change', () => commitSettings());

// Gallery & upload listeners
btnAddImages.addEventListener('click', () => fileInput.click());
btnAddMore.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        fileInput.click();
    }
});

fileInput.addEventListener('change', () => handleFiles(fileInput.files));

btnClearAll.addEventListener('click', async () => {
    try {
        await api.clearImages();
        images = [];
        modal.close();
        renderGallery();
    } catch (err) {
        showToast(err.message, { type: 'error' });
    }
});

btnChooseFolder.addEventListener('click', async () => {
    try {
        const res = await api.chooseFolder();
        if (res.success && res.path) {
            outputDirInput.value = res.path;
            updateButtons();
        }
    } catch (err) {
        showToast(err.message, { type: 'error' });
    }
});

outputDirInput.addEventListener('input', updateButtons);
outputDirInput.addEventListener('change', () => {
    api.setOutputDir(outputDirInput.value.trim()).catch((err) => showToast(err.message, { type: 'error' }));
});

btnSaveAll.addEventListener('click', () => handleSave(null));

// Window-wide drag & drop
window.addEventListener('dragenter', (e) => {
    e.preventDefault();
    dragCounter += 1;
    if (images.length > 0) {
        dragOverlay.hidden = false;
    } else {
        dropZone.classList.add('drag-over');
    }
});

window.addEventListener('dragover', (e) => {
    e.preventDefault();
});

window.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dragCounter = Math.max(0, dragCounter - 1);
    if (dragCounter === 0) {
        dragOverlay.hidden = true;
        dropZone.classList.remove('drag-over');
    }
});

window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragCounter = 0;
    dragOverlay.hidden = true;
    dropZone.classList.remove('drag-over');
    if (e.dataTransfer?.files?.length) {
        handleFiles(e.dataTransfer.files);
    }
});

async function init() {
    try {
        const [cfg, list] = await Promise.all([api.getConfig(), api.getImages()]);
        model640Available = Boolean(cfg.model_640_available);
        poseAvailable = Boolean(cfg.pose_model_available);
        segAvailable = Boolean(cfg.seg_model_available);

        if (!cfg.model_available) {
            modelStatusPill.classList.add('error');
            modelStatusText.textContent = 'Model missing (320n.onnx)';
            showToast(cfg.model_error || 'NudeNet 320n.onnx model is not loaded.', { type: 'error' });
        }
        applySettingsToDom(cfg.settings);
        if (cfg.output_dir) {
            outputDirInput.value = cfg.output_dir;
        }
        images = Array.isArray(list.images) ? list.images : [];
        renderGallery();
    } catch (err) {
        showToast(`Failed to connect to local server: ${err.message}`, { type: 'error' });
    }
}

init();
