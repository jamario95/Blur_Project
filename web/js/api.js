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

export function uploadFiles(fileList, { onProgress = null, signal = null } = {}) {
    const form = new FormData();
    for (const file of fileList) {
        form.append('files', file, file.name);
    }

    return new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open('POST', '/api/images');
        xhr.setRequestHeader('X-BlurStudio-Token', getCsrfToken());

        if (signal) {
            if (signal.aborted) {
                reject(new DOMException('Upload cancelled', 'AbortError'));
                return;
            }
            signal.addEventListener('abort', () => xhr.abort(), { once: true });
        }

        xhr.upload.onprogress = (e) => {
            if (onProgress && e.lengthComputable && e.total > 0) {
                onProgress({ loaded: e.loaded, total: e.total, ratio: Math.min(1, e.loaded / e.total) });
            }
        };

        xhr.onload = () => {
            let data = {};
            try {
                data = JSON.parse(xhr.responseText || '{}');
            } catch {
                data = {};
            }
            if (xhr.status >= 200 && xhr.status < 300) {
                resolve(data);
            } else {
                const err = new Error(data.error || `Request failed (${xhr.status})`);
                err.status = xhr.status;
                err.data = data;
                reject(err);
            }
        };

        xhr.onerror = () => reject(new Error('Network error while uploading image'));
        xhr.onabort = () => reject(new DOMException('Upload cancelled', 'AbortError'));
        xhr.send(form);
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

export async function downloadReport(imageId = null) {
    const url = imageId
        ? `/api/images/${encodeURIComponent(imageId)}/report?download=1`
        : '/api/reports?download=1';
    const resp = await fetch(url);
    if (!resp.ok) {
        const data = await resp.json().catch(() => ({}));
        throw new Error(data.error || `Failed to export report (${resp.status})`);
    }
    const blob = await resp.blob();
    const disp = resp.headers.get('Content-Disposition') || '';
    const match = disp.match(/filename="([^"]+)"/i);
    const filename = match ? match[1] : (imageId ? 'photo_report.json' : 'blurstudio_reports.json');
    const objUrl = URL.createObjectURL(blob);
    try {
        const a = document.createElement('a');
        a.href = objUrl;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
    } finally {
        setTimeout(() => URL.revokeObjectURL(objUrl), 1000);
    }
    return filename;
}
