// Blur Studio — API client (attaches per-session CSRF token to all state-changing calls)

function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute('content') || '' : '';
}

async function requestJson(url, options = {}) {
    const headers = new Headers(options.headers || {});
    if (options.method && options.method !== 'GET') {
        headers.set('X-BlurStudio-Token', getCsrfToken());
    }
    const resp = await fetch(url, { ...options, headers });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
        const msg = data.error || `Request failed (${resp.status})`;
        const err = new Error(msg);
        err.status = resp.status;
        err.data = data;
        throw err;
    }
    return data;
}

function postJson(url, body = {}) {
    return requestJson(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
}

export function getConfig() {
    return requestJson('/api/config');
}

export function updateSettings(settings) {
    return postJson('/api/settings', settings);
}

export function loadExternalModel(path = '') {
    return postJson('/api/load-model', path ? { path } : {});
}

export function updateRegions(imageId, payload) {
    return postJson(`/api/images/${encodeURIComponent(imageId)}/regions`, payload);
}

export function getImages() {
    return requestJson('/api/images');
}

export function uploadFiles(fileList) {
    const form = new FormData();
    for (const file of fileList) {
        form.append('files', file, file.name);
    }
    return requestJson('/api/images', {
        method: 'POST',
        body: form,
    });
}

export function updateSensitivity(imageId, sensitivity) {
    return postJson(`/api/images/${encodeURIComponent(imageId)}/sensitivity`, { sensitivity });
}

export function deleteImage(imageId) {
    return postJson(`/api/images/${encodeURIComponent(imageId)}/delete`, {});
}

export function clearImages() {
    return postJson('/api/clear', {});
}

export function setOutputDir(outputDir) {
    return postJson('/api/output-dir', { output_dir: outputDir });
}

export function chooseFolder() {
    return postJson('/api/choose-folder', { title: 'Choose output folder for blurred photos:' });
}

export function openFolder(folderPath) {
    return postJson('/api/open-folder', { folder_path: folderPath });
}

export function saveImages(outputDir, imageId = null) {
    const body = { output_dir: outputDir };
    if (imageId) {
        body.image_id = imageId;
    }
    return postJson('/api/save', body);
}
