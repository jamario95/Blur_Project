// Blur Studio — Full-screen review modal (side-by-side, compare slider, interactive boxes, keyboard)

export function createReviewModal({
    getImages,
    onSensitivityCommit,
    onRegionAction,
    onSaveSingle,
}) {
    const backdrop = document.getElementById('review-modal');
    const filenameEl = document.getElementById('modal-filename');
    const counterEl = document.getElementById('modal-counter');
    const badgesEl = document.getElementById('modal-badges');

    const btnSide = document.getElementById('btn-view-side');
    const btnSlider = document.getElementById('btn-view-slider');
    const btnToggleBoxes = document.getElementById('btn-toggle-boxes');
    const btnAddBoxMode = document.getElementById('btn-add-box-mode');
    const btnResetRegions = document.getElementById('btn-reset-regions');
    const editHint = document.getElementById('modal-edit-hint');

    const sideContainer = document.getElementById('view-side-container');
    const sliderContainer = document.getElementById('view-slider-container');

    const modalOrigImg = document.getElementById('modal-orig-img');
    const modalBlurredImg = document.getElementById('modal-blurred-img');
    const blurStage = document.getElementById('blur-stage');
    const regionOverlay = document.getElementById('region-overlay');
    const drawRect = document.getElementById('draw-rect');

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
    let showBoxes = true;
    let addBoxMode = false;
    let splitPct = 50;
    let draggingSlider = false;
    let drawingBox = null; // { startX, startY }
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
        if (viewMode === 'slider' && addBoxMode) {
            setAddBoxMode(false);
        }
    }

    function setShowBoxes(flag) {
        showBoxes = Boolean(flag);
        btnToggleBoxes.classList.toggle('active-toggle', showBoxes);
        regionOverlay.hidden = !showBoxes;
    }

    function setAddBoxMode(flag) {
        addBoxMode = Boolean(flag);
        btnAddBoxMode.classList.toggle('active-toggle', addBoxMode);
        blurStage.classList.toggle('drawing-mode', addBoxMode);
        editHint.textContent = addBoxMode
            ? '(drag on photo to add manual blur box)'
            : '(click box to ignore/restore)';
        if (addBoxMode && viewMode !== 'side') {
            setViewMode('side');
        }
    }

    function formatLabel(reg) {
        if (reg.kind === 'manual') return 'MANUAL';
        if (reg.kind === 'pelvis_ellipse') return 'SAFETY PELVIS';
        if (reg.kind === 'chest_span') return 'CHEST SPAN';
        const short = String(reg.label || '').replace('_EXPOSED', '').replace('_', ' ');
        return reg.score != null ? `${short} ${Number(reg.score).toFixed(2)}` : short;
    }

    function renderOverlay(rec) {
        regionOverlay.replaceChildren();
        const regions = Array.isArray(rec.regions) ? rec.regions : [];
        let hasEdits = Number(rec.manual_count || 0) > 0;

        for (const reg of regions) {
            if (reg.disabled) hasEdits = true;
            const nb = reg.norm_box;
            if (!Array.isArray(nb) || nb.length !== 4) continue;
            const [nx1, ny1, nx2, ny2] = nb;

            const boxEl = document.createElement('div');
            boxEl.className = 'region-box';
            if (reg.kind === 'pelvis_ellipse' || reg.kind === 'chest_span') {
                boxEl.classList.add('kind-safety');
            } else if (reg.kind === 'manual') {
                boxEl.classList.add('kind-manual');
            }
            if (reg.disabled) {
                boxEl.classList.add('disabled');
            }
            boxEl.dataset.regionId = reg.id;
            boxEl.style.left = `${(nx1 * 100).toFixed(3)}%`;
            boxEl.style.top = `${(ny1 * 100).toFixed(3)}%`;
            boxEl.style.width = `${(Math.max(0.005, nx2 - nx1) * 100).toFixed(3)}%`;
            boxEl.style.height = `${(Math.max(0.005, ny2 - ny1) * 100).toFixed(3)}%`;
            boxEl.title = reg.kind === 'manual'
                ? 'Click to remove manual blur box'
                : (reg.disabled ? 'Click to restore blur' : 'Click to ignore this box');

            const tag = document.createElement('span');
            tag.className = 'region-tag';
            tag.textContent = formatLabel(reg);
            boxEl.appendChild(tag);

            boxEl.addEventListener('click', (e) => {
                if (addBoxMode) return;
                e.stopPropagation();
                if (currentId && onRegionAction) {
                    onRegionAction(currentId, { action: 'toggle', region_id: reg.id });
                }
            });

            regionOverlay.appendChild(boxEl);
        }

        btnResetRegions.hidden = !hasEdits;
        regionOverlay.hidden = !showBoxes;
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
        renderOverlay(rec);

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
        setShowBoxes(showBoxes);
        setAddBoxMode(false);
        renderCurrent();
        backdrop.hidden = false;
        document.body.style.overflow = 'hidden';
    }

    function close() {
        backdrop.hidden = true;
        currentId = null;
        setAddBoxMode(false);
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
    btnToggleBoxes.addEventListener('click', () => setShowBoxes(!showBoxes));
    btnAddBoxMode.addEventListener('click', () => setAddBoxMode(!addBoxMode));
    btnResetRegions.addEventListener('click', () => {
        if (currentId && onRegionAction) {
            onRegionAction(currentId, { action: 'reset_regions' });
        }
    });
    btnPrev.addEventListener('click', () => step(-1));
    btnNext.addEventListener('click', () => step(1));
    btnClose.addEventListener('click', close);
    btnSave.addEventListener('click', () => {
        if (currentId) onSaveSingle(currentId);
    });

    backdrop.addEventListener('click', (e) => {
        if (e.target === backdrop) close();
    });

    // Drawing manual blur box on Blurred stage
    blurStage.addEventListener('pointerdown', (e) => {
        if (!addBoxMode || e.button !== 0) return;
        const rect = modalBlurredImg.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        drawingBox = { startX: nx, startY: ny, curX: nx, curY: ny };
        blurStage.setPointerCapture(e.pointerId);
        drawRect.hidden = false;
        drawRect.style.left = `${(nx * 100).toFixed(2)}%`;
        drawRect.style.top = `${(ny * 100).toFixed(2)}%`;
        drawRect.style.width = '0%';
        drawRect.style.height = '0%';
    });

    blurStage.addEventListener('pointermove', (e) => {
        if (!drawingBox) return;
        const rect = modalBlurredImg.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        drawingBox.curX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        drawingBox.curY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        const x1 = Math.min(drawingBox.startX, drawingBox.curX);
        const y1 = Math.min(drawingBox.startY, drawingBox.curY);
        const w = Math.abs(drawingBox.curX - drawingBox.startX);
        const h = Math.abs(drawingBox.curY - drawingBox.startY);
        drawRect.style.left = `${(x1 * 100).toFixed(2)}%`;
        drawRect.style.top = `${(y1 * 100).toFixed(2)}%`;
        drawRect.style.width = `${(w * 100).toFixed(2)}%`;
        drawRect.style.height = `${(h * 100).toFixed(2)}%`;
    });

    function finishDrawBox() {
        if (!drawingBox) return;
        const x1 = Math.min(drawingBox.startX, drawingBox.curX);
        const y1 = Math.min(drawingBox.startY, drawingBox.curY);
        const x2 = Math.max(drawingBox.startX, drawingBox.curX);
        const y2 = Math.max(drawingBox.startY, drawingBox.curY);
        drawingBox = null;
        drawRect.hidden = true;
        if (x2 - x1 >= 0.01 && y2 - y1 >= 0.01 && currentId && onRegionAction) {
            onRegionAction(currentId, { action: 'add_manual', norm_box: [x1, y1, x2, y2] });
        }
    }

    blurStage.addEventListener('pointerup', finishDrawBox);
    blurStage.addEventListener('pointercancel', () => {
        drawingBox = null;
        drawRect.hidden = true;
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
            if (addBoxMode) {
                setAddBoxMode(false);
            } else {
                close();
            }
        } else if (e.key === 'ArrowLeft' && !inRange) {
            e.preventDefault();
            step(-1);
        } else if (e.key === 'ArrowRight' && !inRange) {
            e.preventDefault();
            step(1);
        } else if ((e.key === 'v' || e.key === 'V') && tag !== 'INPUT') {
            e.preventDefault();
            setViewMode(viewMode === 'side' ? 'slider' : 'side');
        } else if ((e.key === 'b' || e.key === 'B') && tag !== 'INPUT') {
            e.preventDefault();
            setShowBoxes(!showBoxes);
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
