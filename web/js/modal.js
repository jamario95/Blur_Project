// Blur Studio — Full-screen review modal (side-by-side, compare slider, sensitivity, keyboard)

export function createReviewModal({
    getImages,
    onSensitivityCommit,
    onSaveSingle,
}) {
    const backdrop = document.getElementById('review-modal');
    const filenameEl = document.getElementById('modal-filename');
    const counterEl = document.getElementById('modal-counter');
    const badgesEl = document.getElementById('modal-badges');

    const btnSide = document.getElementById('btn-view-side');
    const btnSlider = document.getElementById('btn-view-slider');
    const sideContainer = document.getElementById('view-side-container');
    const sliderContainer = document.getElementById('view-slider-container');

    const modalOrigImg = document.getElementById('modal-orig-img');
    const modalBlurredImg = document.getElementById('modal-blurred-img');
    const sliderFrame = document.getElementById('slider-frame');
    const sliderOrigImg = document.getElementById('slider-orig-img');
    const sliderBlurredImg = document.getElementById('slider-blurred-img');
    const sliderDivider = document.getElementById('slider-divider');

    const sensitivitySlider = document.getElementById('sensitivity-slider');
    const sensitivityValue = document.getElementById('sensitivity-value');
    const regionCountEl = document.getElementById('region-count');

    const btnPrev = document.getElementById('btn-modal-prev');
    const btnNext = document.getElementById('btn-modal-next');
    const btnSave = document.getElementById('btn-modal-save');
    const btnClose = document.getElementById('btn-modal-close');

    let currentId = null;
    let viewMode = 'side'; // 'side' | 'slider'
    let splitPct = 50;
    let draggingSlider = false;
    let pendingRequestId = 0;

    function sensitivityToThreshold(pct) {
        const clamped = Math.max(0, Math.min(100, Number(pct)));
        return 0.60 - (clamped / 100) * (0.60 - 0.05);
    }

    function setSplit(pct) {
        splitPct = Math.max(0, Math.min(100, pct));
        sliderBlurredImg.style.clipPath = `inset(0 0 0 ${splitPct}%)`;
        sliderDivider.style.left = `${splitPct}%`;
        sliderDivider.setAttribute('aria-valuenow', String(Math.round(splitPct)));
    }

    function setViewMode(mode) {
        viewMode = mode === 'slider' ? 'slider' : 'side';
        btnSide.classList.toggle('active', viewMode === 'side');
        btnSlider.classList.toggle('active', viewMode === 'slider');
        sideContainer.hidden = viewMode !== 'side';
        sliderContainer.hidden = viewMode !== 'slider';
    }

    function renderBadges(rec) {
        badgesEl.replaceChildren();
        if (rec.no_detections) {
            const b = document.createElement('span');
            b.className = 'badge badge-danger';
            b.textContent = '0 blurred';
            badgesEl.appendChild(b);
        } else {
            const b = document.createElement('span');
            b.className = 'badge badge-ok';
            b.textContent = `${rec.blurred_count} blurred`;
            badgesEl.appendChild(b);
        }
        if (rec.needs_check) {
            const w = document.createElement('span');
            w.className = 'badge badge-warning';
            w.textContent = 'Check';
            badgesEl.appendChild(w);
        }
        if (rec.safety_count > 0) {
            const s = document.createElement('span');
            s.className = 'badge badge-info';
            s.textContent = `Safety net (${rec.safety_count})`;
            s.title = Array.isArray(rec.qc_flags) ? rec.qc_flags.join(', ') : '';
            badgesEl.appendChild(s);
        }
        if (Array.isArray(rec.qc_flags) && rec.qc_flags.includes('exposed_without_person')) {
            const u = document.createElement('span');
            u.className = 'badge badge-warning';
            u.textContent = 'No person';
            badgesEl.appendChild(u);
        }
    }

    function renderCurrent() {
        const list = getImages();
        const idx = list.findIndex((item) => item.id === currentId);
        if (idx === -1) {
            close();
            return;
        }
        const rec = list[idx];
        filenameEl.textContent = rec.filename;
        counterEl.textContent = `${idx + 1} / ${list.length}`;
        renderBadges(rec);

        modalOrigImg.src = rec.orig_url;
        modalBlurredImg.src = rec.blurred_url;
        sliderOrigImg.src = rec.orig_url;
        sliderBlurredImg.src = rec.blurred_url;

        sensitivitySlider.value = String(rec.sensitivity);
        sensitivityValue.textContent = `${rec.sensitivity}% (threshold ${Number(rec.threshold).toFixed(2)})`;
        const safetySuffix = rec.safety_count > 0 ? ` (+${rec.safety_count} safety net)` : '';
        regionCountEl.textContent = `${rec.blurred_count} of ${rec.total_candidates} regions blurred${safetySuffix}`;

        btnPrev.disabled = list.length <= 1;
        btnNext.disabled = list.length <= 1;
    }

    function open(imageId) {
        currentId = imageId;
        setSplit(50);
        setViewMode(viewMode);
        renderCurrent();
        backdrop.hidden = false;
        document.body.style.overflow = 'hidden';
    }

    function close() {
        backdrop.hidden = true;
        currentId = null;
        document.body.style.overflow = '';
    }

    function step(delta) {
        const list = getImages();
        if (list.length <= 1) return;
        const idx = list.findIndex((item) => item.id === currentId);
        if (idx === -1) return;
        const nextIdx = (idx + delta + list.length) % list.length;
        currentId = list[nextIdx].id;
        renderCurrent();
    }

    function updateSplitFromClientX(clientX) {
        const rect = sliderFrame.getBoundingClientRect();
        if (rect.width <= 0) return;
        setSplit(((clientX - rect.left) / rect.width) * 100);
    }

    btnSide.addEventListener('click', () => setViewMode('side'));
    btnSlider.addEventListener('click', () => setViewMode('slider'));
    btnPrev.addEventListener('click', () => step(-1));
    btnNext.addEventListener('click', () => step(1));
    btnClose.addEventListener('click', close);
    btnSave.addEventListener('click', () => {
        if (currentId) onSaveSingle(currentId);
    });

    backdrop.addEventListener('click', (e) => {
        if (e.target === backdrop) close();
    });

    sliderFrame.addEventListener('pointerdown', (e) => {
        draggingSlider = true;
        sliderFrame.setPointerCapture(e.pointerId);
        updateSplitFromClientX(e.clientX);
    });
    sliderFrame.addEventListener('pointermove', (e) => {
        if (draggingSlider) updateSplitFromClientX(e.clientX);
    });
    sliderFrame.addEventListener('pointerup', () => {
        draggingSlider = false;
    });
    sliderFrame.addEventListener('pointercancel', () => {
        draggingSlider = false;
    });

    sensitivitySlider.addEventListener('input', () => {
        const pct = Number(sensitivitySlider.value);
        const thr = sensitivityToThreshold(pct);
        sensitivityValue.textContent = `${pct}% (threshold ${thr.toFixed(2)})`;
    });

    sensitivitySlider.addEventListener('pointerup', () => {
        sensitivitySlider.blur();
    });

    sensitivitySlider.addEventListener('change', async () => {
        sensitivitySlider.blur();
        if (!currentId) return;
        const targetId = currentId;
        const pct = Number(sensitivitySlider.value);
        const reqId = ++pendingRequestId;
        regionCountEl.textContent = 'Recalculating...';
        try {
            const updated = await onSensitivityCommit(targetId, pct);
            if (reqId === pendingRequestId && currentId === updated.id) {
                renderCurrent();
            }
        } catch {
            if (currentId === targetId) renderCurrent();
        }
    });

    document.addEventListener('keydown', (e) => {
        if (backdrop.hidden) return;
        const tag = (e.target && e.target.tagName) || '';
        const inRange = e.target === sensitivitySlider;

        if (e.key === 'Escape') {
            e.preventDefault();
            close();
        } else if (e.key === 'ArrowLeft' && !inRange) {
            e.preventDefault();
            step(-1);
        } else if (e.key === 'ArrowRight' && !inRange) {
            e.preventDefault();
            step(1);
        } else if ((e.key === 'v' || e.key === 'V') && tag !== 'INPUT') {
            e.preventDefault();
            setViewMode(viewMode === 'side' ? 'slider' : 'side');
        } else if ((e.key === 's' || e.key === 'S') && tag !== 'INPUT') {
            e.preventDefault();
            if (currentId) onSaveSingle(currentId);
        }
    });

    return {
        open,
        close,
        refresh: () => {
            if (!backdrop.hidden && currentId) renderCurrent();
        },
        isOpen: () => !backdrop.hidden,
    };
}
