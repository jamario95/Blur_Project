// Blur Studio — Full-screen review modal (side-by-side, compare slider, interactive boxes, keyboard)

export function createReviewModal({
    getImages,
    onSensitivityCommit,
    onRegionAction,
    onSaveSingle,
    onExportReport,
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

    const sidebarCountEl = document.getElementById('sidebar-regions-count');
    const btnSidebarAddBox = document.getElementById('btn-sidebar-add-box');
    const btnSidebarReset = document.getElementById('btn-sidebar-reset');
    const chkShowFrames = document.getElementById('chk-show-frames');
    const regionsListEl = document.getElementById('regions-list');
    const sidebarNudgeEl = document.getElementById('sidebar-nudge');
    const sidebarNudgeTitleEl = document.getElementById('sidebar-nudge-title');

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
    const btnExportJson = document.getElementById('btn-modal-export-json');
    const btnSave = document.getElementById('btn-modal-save');
    const btnClose = document.getElementById('btn-modal-close');

    let currentId = null;
    let viewMode = 'side'; // 'side' | 'slider'
    let showBoxes = true;
    let addBoxMode = false;
    let selectedRegionId = null;
    let splitPct = 50;
    let draggingSlider = false;
    let drawingBox = null; // { startX, startY, curX, curY }
    let dragBoxState = null; // { regionId, mode, startClientX, startClientY, startNorm, curNorm, boxEl, imgRect, moved }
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

    function updateEditHint() {
        if (addBoxMode) {
            editHint.textContent = '(drag on photo to draw new blur box)';
        } else if (!showBoxes) {
            editHint.textContent = '(frames hidden — clean blur preview)';
        } else {
            editHint.textContent = '(drag box to move, corner to resize)';
        }
    }

    function setShowBoxes(flag) {
        showBoxes = Boolean(flag);
        btnToggleBoxes.classList.toggle('active-toggle', showBoxes);
        btnToggleBoxes.textContent = showBoxes ? 'Hide frames' : 'Show frames';
        if (chkShowFrames) {
            chkShowFrames.checked = showBoxes;
        }
        regionOverlay.hidden = !showBoxes;
        updateEditHint();
    }

    function setAddBoxMode(flag) {
        addBoxMode = Boolean(flag);
        btnAddBoxMode.classList.toggle('active-toggle', addBoxMode);
        if (btnSidebarAddBox) {
            btnSidebarAddBox.classList.toggle('active-toggle', addBoxMode);
            btnSidebarAddBox.textContent = addBoxMode ? 'Cancel draw' : '+ Create box';
        }
        blurStage.classList.toggle('drawing-mode', addBoxMode);
        if (addBoxMode && viewMode !== 'side') {
            setViewMode('side');
        }
        if (addBoxMode && !showBoxes) {
            setShowBoxes(true);
        } else {
            updateEditHint();
        }
    }

    function selectRegion(regionId) {
        selectedRegionId = regionId || null;
        if (selectedRegionId && viewMode !== 'side') {
            setViewMode('side');
        }
        renderCurrent();
    }

    function formatLabel(reg) {
        if (reg.kind === 'manual') return 'MANUAL';
        if (reg.kind === 'pelvis_ellipse') return 'SAFETY PELVIS';
        if (reg.kind === 'chest_span') return 'CHEST SPAN';
        const short = String(reg.label || '').replace('_EXPOSED', '').replace('_', ' ');
        return reg.score != null ? `${short} ${Number(reg.score).toFixed(2)}` : short;
    }

    function applyBoxStyle(boxEl, normBox) {
        const [nx1, ny1, nx2, ny2] = normBox;
        boxEl.style.left = `${(nx1 * 100).toFixed(3)}%`;
        boxEl.style.top = `${(ny1 * 100).toFixed(3)}%`;
        boxEl.style.width = `${(Math.max(0.008, nx2 - nx1) * 100).toFixed(3)}%`;
        boxEl.style.height = `${(Math.max(0.008, ny2 - ny1) * 100).toFixed(3)}%`;
    }

    function clampNormBox(nx1, ny1, nx2, ny2) {
        const minSize = 0.015;
        let x1 = Math.max(0, Math.min(1 - minSize, nx1));
        let y1 = Math.max(0, Math.min(1 - minSize, ny1));
        let x2 = Math.max(x1 + minSize, Math.min(1, nx2));
        let y2 = Math.max(y1 + minSize, Math.min(1, ny2));
        return [
            Number(x1.toFixed(5)),
            Number(y1.toFixed(5)),
            Number(x2.toFixed(5)),
            Number(y2.toFixed(5)),
        ];
    }

    function renderRegions(rec) {
        regionOverlay.replaceChildren();
        regionsListEl.replaceChildren();

        const regions = Array.isArray(rec.regions) ? rec.regions : [];
        if (selectedRegionId && !regions.some((r) => r.id === selectedRegionId)) {
            selectedRegionId = null;
        }
        if (!selectedRegionId && regions.length > 0) {
            selectedRegionId = regions[0].id;
        }

        const hasEdits = Boolean(
            rec.has_region_edits
            || Number(rec.manual_count || 0) > 0
            || regions.some((r) => r.disabled || r.kind === 'manual')
        );

        let selectedRegion = null;

        for (const reg of regions) {
            const nb = Array.isArray(reg.norm_box) && reg.norm_box.length === 4 ? reg.norm_box : null;
            const isSelected = reg.id === selectedRegionId;
            if (isSelected) selectedRegion = reg;

            // 1. Photo overlay box (select, move, resize)
            if (nb) {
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
                if (isSelected) {
                    boxEl.classList.add('selected');
                }
                boxEl.dataset.regionId = reg.id;
                applyBoxStyle(boxEl, nb);
                boxEl.title = 'Drag to move box · Drag corner handle to resize';

                const tag = document.createElement('span');
                tag.className = 'region-tag';
                tag.textContent = formatLabel(reg);
                boxEl.appendChild(tag);

                const handle = document.createElement('div');
                handle.className = 'region-resize-handle';
                handle.title = 'Drag to resize box';
                handle.addEventListener('pointerdown', (e) => {
                    if (addBoxMode || e.button !== 0) return;
                    e.stopPropagation();
                    const imgRect = modalBlurredImg.getBoundingClientRect();
                    if (imgRect.width <= 0 || imgRect.height <= 0) return;
                    dragBoxState = {
                        regionId: reg.id,
                        mode: 'resize',
                        startClientX: e.clientX,
                        startClientY: e.clientY,
                        startNorm: [...nb],
                        curNorm: [...nb],
                        boxEl,
                        imgRect,
                        moved: false,
                    };
                    boxEl.setPointerCapture(e.pointerId);
                });
                boxEl.appendChild(handle);

                boxEl.addEventListener('pointerdown', (e) => {
                    if (addBoxMode || e.button !== 0) return;
                    if (e.target === handle) return;
                    e.stopPropagation();
                    const imgRect = modalBlurredImg.getBoundingClientRect();
                    if (imgRect.width <= 0 || imgRect.height <= 0) return;
                    dragBoxState = {
                        regionId: reg.id,
                        mode: 'move',
                        startClientX: e.clientX,
                        startClientY: e.clientY,
                        startNorm: [...nb],
                        curNorm: [...nb],
                        boxEl,
                        imgRect,
                        moved: false,
                    };
                    boxEl.setPointerCapture(e.pointerId);
                });

                boxEl.addEventListener('pointermove', (e) => {
                    if (!dragBoxState || dragBoxState.regionId !== reg.id) return;
                    const dxPx = e.clientX - dragBoxState.startClientX;
                    const dyPx = e.clientY - dragBoxState.startClientY;
                    if (Math.hypot(dxPx, dyPx) > 3) {
                        dragBoxState.moved = true;
                    }
                    const dxN = dxPx / dragBoxState.imgRect.width;
                    const dyN = dyPx / dragBoxState.imgRect.height;
                    const [sx1, sy1, sx2, sy2] = dragBoxState.startNorm;
                    if (dragBoxState.mode === 'move') {
                        const w = sx2 - sx1;
                        const h = sy2 - sy1;
                        const nx1 = Math.max(0, Math.min(1 - w, sx1 + dxN));
                        const ny1 = Math.max(0, Math.min(1 - h, sy1 + dyN));
                        dragBoxState.curNorm = clampNormBox(nx1, ny1, nx1 + w, ny1 + h);
                    } else {
                        dragBoxState.curNorm = clampNormBox(sx1, sy1, sx2 + dxN, sy2 + dyN);
                    }
                    applyBoxStyle(dragBoxState.boxEl, dragBoxState.curNorm);
                });

                const finishBoxDrag = () => {
                    if (!dragBoxState || dragBoxState.regionId !== reg.id) return;
                    const state = dragBoxState;
                    dragBoxState = null;
                    if (state.moved && currentId && onRegionAction) {
                        selectedRegionId = reg.id;
                        onRegionAction(currentId, {
                            action: 'update_box',
                            region_id: reg.id,
                            norm_box: state.curNorm,
                        });
                    } else {
                        selectRegion(reg.id);
                    }
                };

                boxEl.addEventListener('pointerup', finishBoxDrag);
                boxEl.addEventListener('pointercancel', () => {
                    if (!dragBoxState || dragBoxState.regionId !== reg.id) return;
                    applyBoxStyle(boxEl, dragBoxState.startNorm);
                    dragBoxState = null;
                });

                regionOverlay.appendChild(boxEl);
            }

            // 2. Sidebar list item (checkbox toggle, focus/select, delete)
            const row = document.createElement('div');
            row.className = 'region-list-item';
            if (reg.kind === 'pelvis_ellipse' || reg.kind === 'chest_span') {
                row.classList.add('kind-safety');
            } else if (reg.kind === 'manual') {
                row.classList.add('kind-manual');
            }
            if (reg.disabled) {
                row.classList.add('is-disabled');
            }
            if (isSelected) {
                row.classList.add('is-selected');
            }
            row.dataset.regionId = reg.id;

            const toggleLabel = document.createElement('label');
            toggleLabel.className = 'region-item-toggle';
            toggleLabel.title = reg.disabled ? 'Check to enable blur' : 'Uncheck to disable blur';

            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.className = 'region-item-checkbox';
            checkbox.checked = !reg.disabled;
            checkbox.setAttribute('aria-label', `Toggle ${formatLabel(reg)}`);
            checkbox.addEventListener('change', () => {
                selectedRegionId = reg.id;
                if (currentId && onRegionAction) {
                    onRegionAction(currentId, { action: 'toggle', region_id: reg.id });
                }
            });
            toggleLabel.appendChild(checkbox);

            const focusBtn = document.createElement('button');
            focusBtn.type = 'button';
            focusBtn.className = 'region-item-focus';
            focusBtn.addEventListener('click', () => selectRegion(reg.id));

            const titleLine = document.createElement('span');
            titleLine.className = 'region-item-title';
            const dot = document.createElement('span');
            dot.className = 'region-dot';
            const nameSpan = document.createElement('span');
            nameSpan.textContent = formatLabel(reg);
            titleLine.append(dot, nameSpan);

            const metaLine = document.createElement('span');
            metaLine.className = 'region-item-meta';
            if (Array.isArray(reg.box) && reg.box.length === 4) {
                const [bx1, by1, bx2, by2] = reg.box;
                const bw = Math.max(0, bx2 - bx1);
                const bh = Math.max(0, by2 - by1);
                metaLine.textContent = reg.disabled
                    ? `Disabled · ${bw}×${bh} px`
                    : `${bw}×${bh} px · (${bx1}, ${by1})`;
            } else {
                metaLine.textContent = reg.disabled ? 'Disabled' : 'Active';
            }
            focusBtn.append(titleLine, metaLine);

            const deleteBtn = document.createElement('button');
            deleteBtn.type = 'button';
            deleteBtn.className = 'region-item-delete';
            deleteBtn.title = 'Delete this box';
            deleteBtn.setAttribute('aria-label', `Delete ${formatLabel(reg)}`);
            deleteBtn.textContent = '✕';
            deleteBtn.addEventListener('click', () => {
                if (selectedRegionId === reg.id) selectedRegionId = null;
                if (currentId && onRegionAction) {
                    onRegionAction(currentId, { action: 'delete', region_id: reg.id });
                }
            });

            row.append(toggleLabel, focusBtn, deleteBtn);
            regionsListEl.appendChild(row);
        }

        if (regions.length === 0) {
            const empty = document.createElement('div');
            empty.className = 'regions-empty';
            empty.textContent = 'No blur boxes on this photo. Click "+ Create box" to draw one manually.';
            regionsListEl.appendChild(empty);
        }

        const activeCount = regions.filter((r) => !r.disabled).length;
        sidebarCountEl.textContent = `${activeCount}/${regions.length}`;
        btnResetRegions.hidden = !hasEdits;
        btnSidebarReset.hidden = !hasEdits;
        regionOverlay.hidden = !showBoxes;

        if (selectedRegion && Array.isArray(selectedRegion.norm_box)) {
            sidebarNudgeEl.hidden = false;
            sidebarNudgeTitleEl.textContent = `Adjust: ${formatLabel(selectedRegion)}`;
        } else {
            sidebarNudgeEl.hidden = true;
        }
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
        renderRegions(rec);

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
        selectedRegionId = null;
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
        selectedRegionId = null;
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
    if (chkShowFrames) {
        chkShowFrames.addEventListener('change', () => {
            setShowBoxes(chkShowFrames.checked);
            chkShowFrames.blur();
        });
    }
    btnAddBoxMode.addEventListener('click', () => setAddBoxMode(!addBoxMode));
    btnSidebarAddBox.addEventListener('click', () => setAddBoxMode(!addBoxMode));

    function triggerResetRegions() {
        selectedRegionId = null;
        if (currentId && onRegionAction) {
            onRegionAction(currentId, { action: 'reset_regions' });
        }
    }

    btnResetRegions.addEventListener('click', triggerResetRegions);
    btnSidebarReset.addEventListener('click', triggerResetRegions);

    for (const nudgeBtn of sidebarNudgeEl.querySelectorAll('[data-nudge]')) {
        nudgeBtn.addEventListener('click', () => {
            if (!currentId || !selectedRegionId || !onRegionAction) return;
            const list = getImages();
            const rec = list.find((item) => item.id === currentId);
            const reg = rec?.regions?.find((r) => r.id === selectedRegionId);
            if (!reg || !Array.isArray(reg.norm_box)) return;
            let [nx1, ny1, nx2, ny2] = reg.norm_box;
            const stepAmt = 0.025;
            const dir = nudgeBtn.dataset.nudge;
            if (dir === 'left') {
                const shift = Math.min(nx1, stepAmt);
                nx1 -= shift;
                nx2 -= shift;
            } else if (dir === 'right') {
                const shift = Math.min(1 - nx2, stepAmt);
                nx1 += shift;
                nx2 += shift;
            } else if (dir === 'up') {
                const shift = Math.min(ny1, stepAmt);
                ny1 -= shift;
                ny2 -= shift;
            } else if (dir === 'down') {
                const shift = Math.min(1 - ny2, stepAmt);
                ny1 += shift;
                ny2 += shift;
            } else if (dir === 'grow') {
                nx1 -= stepAmt * 0.5;
                ny1 -= stepAmt * 0.5;
                nx2 += stepAmt * 0.5;
                ny2 += stepAmt * 0.5;
            } else if (dir === 'shrink') {
                if (nx2 - nx1 > 0.04) {
                    nx1 += stepAmt * 0.5;
                    nx2 -= stepAmt * 0.5;
                }
                if (ny2 - ny1 > 0.04) {
                    ny1 += stepAmt * 0.5;
                    ny2 -= stepAmt * 0.5;
                }
            }
            const nextNorm = clampNormBox(nx1, ny1, nx2, ny2);
            onRegionAction(currentId, {
                action: 'update_box',
                region_id: selectedRegionId,
                norm_box: nextNorm,
            });
        });
    }
    btnPrev.addEventListener('click', () => step(-1));
    btnNext.addEventListener('click', () => step(1));
    btnClose.addEventListener('click', close);
    btnSave.addEventListener('click', () => {
        if (currentId) onSaveSingle(currentId);
    });
    if (btnExportJson) {
        btnExportJson.addEventListener('click', () => {
            if (currentId && onExportReport) onExportReport(currentId);
        });
    }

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

    async function finishDrawBox() {
        if (!drawingBox) return;
        const x1 = Math.min(drawingBox.startX, drawingBox.curX);
        const y1 = Math.min(drawingBox.startY, drawingBox.curY);
        const x2 = Math.max(drawingBox.startX, drawingBox.curX);
        const y2 = Math.max(drawingBox.startY, drawingBox.curY);
        drawingBox = null;
        drawRect.hidden = true;
        if (x2 - x1 >= 0.01 && y2 - y1 >= 0.01 && currentId && onRegionAction) {
            setAddBoxMode(false);
            const updated = await onRegionAction(currentId, {
                action: 'add_manual',
                norm_box: [x1, y1, x2, y2],
            });
            const manuals = (updated?.regions || []).filter((r) => r.kind === 'manual');
            if (manuals.length > 0) {
                selectedRegionId = manuals[manuals.length - 1].id;
                renderCurrent();
            }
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
        const inputType = (e.target && e.target.type) || '';
        const isTextInput = tag === 'TEXTAREA' || (tag === 'INPUT' && !['checkbox', 'radio', 'range', 'button'].includes(inputType));
        const inRange = e.target === sensitivitySlider;

        if (e.key === 'Escape') {
            e.preventDefault();
            if (addBoxMode) {
                setAddBoxMode(false);
            } else {
                close();
            }
        } else if (e.key === 'ArrowLeft' && !inRange && !isTextInput) {
            e.preventDefault();
            step(-1);
        } else if (e.key === 'ArrowRight' && !inRange && !isTextInput) {
            e.preventDefault();
            step(1);
        } else if ((e.key === 'v' || e.key === 'V') && !isTextInput) {
            e.preventDefault();
            setViewMode(viewMode === 'side' ? 'slider' : 'side');
        } else if ((e.key === 'b' || e.key === 'B') && !isTextInput) {
            e.preventDefault();
            setShowBoxes(!showBoxes);
        } else if ((e.key === 's' || e.key === 'S') && !isTextInput) {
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
