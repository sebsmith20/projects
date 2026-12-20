const state = {
  jobs: [],
  currentJob: null,
  selectedClipId: null,
  pollTimer: null,
  isPreviewingRendered: false,
};

const els = {
  envBadges: document.getElementById("env-badges"),
  historyCount: document.getElementById("history-count"),
  toggleHistoryBtn: document.getElementById("toggle-history-btn"),
  closeDrawerBtn: document.getElementById("close-drawer-btn"),
  drawerBackdrop: document.getElementById("drawer-backdrop"),
  historyDrawer: document.getElementById("history-drawer"),
  historyList: document.getElementById("history-list"),

  urlForm: document.getElementById("url-form"),
  videoUrl: document.getElementById("video-url"),
  promptHint: document.getElementById("prompt-hint"),
  maxClips: document.getElementById("max-clips"),
  analyzeUrlBtn: document.getElementById("analyze-url-btn"),
  localVideoInput: document.getElementById("local-video-input"),

  statusBanner: document.getElementById("status-banner"),
  statusSpinner: document.getElementById("status-spinner"),
  statusTitle: document.getElementById("status-title"),
  statusDetail: document.getElementById("status-detail"),

  emptyState: document.getElementById("empty-state"),
  workspace: document.getElementById("workspace"),

  sourcePlatform: document.getElementById("source-platform"),
  sourceTitle: document.getElementById("source-title"),
  sourceMeta: document.getElementById("source-meta"),
  analysisEngineTag: document.getElementById("analysis-engine-tag"),
  deleteJobBtn: document.getElementById("delete-job-btn"),
  clipsList: document.getElementById("clips-list"),

  previewClipTitle: document.getElementById("preview-clip-title"),
  previewModeBadge: document.getElementById("preview-mode-badge"),
  phoneViewport: document.getElementById("phone-viewport"),
  previewVideo: document.getElementById("preview-video"),
  cropGuide: document.getElementById("crop-guide"),
  previewPlaceholder: document.getElementById("preview-placeholder"),

  trimStart: document.getElementById("trim-start"),
  trimEnd: document.getElementById("trim-end"),
  cropModeSelect: document.getElementById("crop-mode-select"),
  renderClipBtn: document.getElementById("render-clip-btn"),
  downloadClipBtn: document.getElementById("download-clip-btn"),
  tiktokCaption: document.getElementById("tiktok-caption"),
  copyCaptionBtn: document.getElementById("copy-caption-btn"),
  toast: document.getElementById("toast"),
};

function formatTimecode(sec) {
  const safe = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(safe / 60);
  const rem = (safe % 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${rem}`;
}

function showToast(message) {
  els.toast.textContent = message;
  els.toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => els.toast.classList.add("hidden"), 2600);
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data.detail) detail = data.detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

async function loadHealth() {
  try {
    const health = await api("/api/health");
    const badges = [
      {
        label: health.gemini_configured ? `Gemini (${health.gemini_model})` : "Gemini Key Not Set",
        cls: health.gemini_configured ? "on" : "warn",
      },
      {
        label: health.opencv_available ? "Face Track: OpenCV" : "Face Track: Motion",
        cls: health.opencv_available ? "on" : "warn",
      },
      {
        label: health.ffmpeg_available ? "FFmpeg" : "PyAV Encoder",
        cls: "on",
      },
    ];
    els.envBadges.innerHTML = badges
      .map(
        (b) =>
          `<span class="env-badge"><span class="env-dot ${b.cls}"></span>${b.label}</span>`
      )
      .join("");
  } catch (_) {}
}

async function loadJobs(selectLatest = false) {
  state.jobs = await api("/api/jobs");
  els.historyCount.textContent = String(state.jobs.length);
  renderHistory();

  if (selectLatest && state.jobs.length > 0 && !state.currentJob) {
    selectJob(state.jobs[0].id);
  }
}

function renderHistory() {
  if (!state.jobs.length) {
    els.historyList.innerHTML = `<p style="color: var(--ink-muted); font-size: 13px;">No projects yet. Paste a YouTube or TikTok URL to begin.</p>`;
    return;
  }
  els.historyList.innerHTML = state.jobs
    .map((job) => {
      const active = state.currentJob && state.currentJob.id === job.id ? "active" : "";
      return `
        <div class="history-item ${active}" data-job-id="${job.id}">
          <div class="history-item-title">${escapeHtml(job.title)}</div>
          <div class="history-item-meta">${job.source_platform.toUpperCase()} · ${job.status.toUpperCase()} · ${job.clips.length} clips</div>
        </div>
      `;
    })
    .join("");

  els.historyList.querySelectorAll(".history-item").forEach((node) => {
    node.addEventListener("click", () => {
      selectJob(node.dataset.jobId);
      closeDrawer();
    });
  });
}

async function selectJob(jobId) {
  stopPolling();
  try {
    const job = await api(`/api/jobs/${jobId}`);
    state.currentJob = job;
    state.selectedClipId = job.clips.length ? job.clips[0].id : null;
    renderCurrentJob();
    renderHistory();

    if (needsPolling(job)) {
      startPolling(job.id);
    }
  } catch (err) {
    showToast(err.message);
  }
}

function needsPolling(job) {
  if (!job) return false;
  if (["queued", "downloading", "analyzing"].includes(job.status)) return true;
  return job.clips.some((c) => c.status === "rendering");
}

function startPolling(jobId) {
  stopPolling();
  state.pollTimer = setInterval(async () => {
    try {
      const updated = await api(`/api/jobs/${jobId}`);
      const prevClip = getSelectedClip();
      const prevStatus = prevClip ? prevClip.status : null;

      state.currentJob = updated;
      if (!state.selectedClipId && updated.clips.length) {
        state.selectedClipId = updated.clips[0].id;
      }

      renderCurrentJob();
      await loadJobs(false);

      const nextClip = getSelectedClip();
      if (prevStatus === "rendering" && nextClip && nextClip.status === "rendered") {
        showToast("9:16 TikTok clip rendered!");
        syncPreviewPlayer(true);
      }

      if (!needsPolling(updated)) {
        stopPolling();
      }
    } catch (_) {
      stopPolling();
    }
  }, 1500);
}

function stopPolling() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function getSelectedClip() {
  if (!state.currentJob || !state.selectedClipId) return null;
  return state.currentJob.clips.find((c) => c.id === state.selectedClipId) || null;
}

function renderCurrentJob() {
  const job = state.currentJob;
  if (!job) {
    els.emptyState.classList.remove("hidden");
    els.workspace.classList.add("hidden");
    els.statusBanner.classList.add("hidden");
    return;
  }

  // Status banner for active or failed jobs
  if (["queued", "downloading", "analyzing"].includes(job.status)) {
    els.statusBanner.classList.remove("hidden", "error");
    els.statusSpinner.classList.remove("hidden");
    els.statusTitle.textContent = job.title || "Processing video...";
    els.statusDetail.textContent = job.progress_message;
  } else if (job.status === "failed") {
    els.statusBanner.classList.remove("hidden");
    els.statusBanner.classList.add("error");
    els.statusSpinner.classList.add("hidden");
    els.statusTitle.textContent = "Processing failed";
    els.statusDetail.textContent = job.error || "An unexpected error occurred.";
  } else {
    els.statusBanner.classList.add("hidden");
  }

  if (job.status !== "ready" && job.clips.length === 0) {
    els.emptyState.classList.add("hidden");
    els.workspace.classList.add("hidden");
    return;
  }

  els.emptyState.classList.add("hidden");
  els.workspace.classList.remove("hidden");

  els.sourcePlatform.textContent = (job.source_platform || "video").toUpperCase();
  els.sourceTitle.textContent = job.title;
  els.sourceMeta.textContent = `${formatTimecode(job.duration_seconds)} · ${job.width}×${job.height} · ${Math.round(job.fps || 30)} fps`;
  els.analysisEngineTag.textContent = job.analysis_engine || "ready";

  renderClipsList();
  renderSelectedClipInspector();
}

function renderClipsList() {
  const job = state.currentJob;
  if (!job || !job.clips.length) {
    els.clipsList.innerHTML = `<p style="color: var(--ink-muted);">No highlight clips were detected.</p>`;
    return;
  }

  els.clipsList.innerHTML = job.clips
    .map((clip, index) => {
      const selected = clip.id === state.selectedClipId ? "selected" : "";
      const dur = Math.max(0, clip.end_seconds - clip.start_seconds).toFixed(1);
      const scoreHigh = clip.virality_score >= 85 ? "high" : "";
      const statusChip =
        clip.status === "rendered"
          ? `<span class="meta-chip rendered">9:16 READY</span>`
          : clip.status === "rendering"
          ? `<span class="meta-chip rendering">RENDERING...</span>`
          : clip.status === "failed"
          ? `<span class="meta-chip failed">RENDER FAILED</span>`
          : "";

      const errorBlock =
        clip.status === "failed" && clip.error
          ? `<p class="clip-error mono">${escapeHtml(clip.error)}</p>`
          : "";

      return `
        <article class="clip-card ${selected}" data-clip-id="${clip.id}" role="listitem">
          <div class="clip-card-top">
            <div class="clip-title-row">
              <span class="clip-rank">#${index + 1}</span>
              <h3 class="clip-title">${escapeHtml(clip.title)}</h3>
            </div>
            <span class="score-pill ${scoreHigh}">${clip.virality_score}/100</span>
          </div>
          <p class="clip-reason">${escapeHtml(clip.reason || "Highlight candidate selected for short-form engagement.")}</p>
          ${errorBlock}
          <div class="clip-footer">
            <div class="clip-meta-tags">
              <span class="meta-chip">${formatTimecode(clip.start_seconds)} → ${formatTimecode(clip.end_seconds)} (${dur}s)</span>
              <span class="meta-chip">${escapeHtml(clip.category)}</span>
              ${statusChip}
            </div>
            <div class="clip-quick-actions">
              ${
                clip.status === "rendered"
                  ? `<a class="btn btn-success btn-xs" href="/api/jobs/${job.id}/clips/${clip.id}/video?download=1" download onclick="event.stopPropagation()">Download MP4</a>`
                  : `<button class="btn btn-secondary btn-xs quick-render-btn" data-clip-id="${clip.id}" type="button" ${clip.status === "rendering" ? "disabled" : ""}>${clip.status === "rendering" ? "Rendering..." : "Render 9:16"}</button>`
              }
            </div>
          </div>
        </article>
      `;
    })
    .join("");

  els.clipsList.querySelectorAll(".clip-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedClipId = card.dataset.clipId;
      renderClipsList();
      renderSelectedClipInspector();
      syncPreviewPlayer(true);
    });
  });

  els.clipsList.querySelectorAll(".quick-render-btn").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      state.selectedClipId = btn.dataset.clipId;
      renderClipsList();
      renderSelectedClipInspector();
      handleRenderClip();
    });
  });
}

function renderSelectedClipInspector() {
  const job = state.currentJob;
  const clip = getSelectedClip();
  if (!job || !clip) {
    els.previewClipTitle.textContent = "Select a clip";
    els.previewPlaceholder.classList.remove("hidden");
    return;
  }

  els.previewPlaceholder.classList.add("hidden");
  els.previewClipTitle.textContent = clip.title;
  els.trimStart.value = clip.start_seconds;
  els.trimEnd.value = clip.end_seconds;
  els.cropModeSelect.value = clip.crop_mode;
  els.tiktokCaption.value = clip.suggested_caption || "";

  const isRendered = clip.status === "rendered";
  const isRendering = clip.status === "rendering";

  els.renderClipBtn.disabled = isRendering;
  els.renderClipBtn.textContent = isRendering
    ? "Rendering 9:16 MP4..."
    : isRendered
    ? "Re-render 9:16 Clip"
    : "Render 9:16 TikTok Clip";

  if (isRendered) {
    els.downloadClipBtn.href = `/api/jobs/${job.id}/clips/${clip.id}/video?download=1`;
    els.downloadClipBtn.classList.remove("hidden");
    els.previewModeBadge.textContent = "9:16 RENDERED";
    els.previewModeBadge.classList.add("ready");
    els.cropGuide.classList.add("hidden");
  } else {
    els.downloadClipBtn.classList.add("hidden");
    els.previewModeBadge.textContent = "SOURCE PREVIEW";
    els.previewModeBadge.classList.remove("ready");
    els.cropGuide.classList.remove("hidden");
  }

  els.phoneViewport.classList.toggle("blur-preview", !isRendered && clip.crop_mode === "blur_fit");

  // Load video into player if needed
  const desiredSrc = isRendered
    ? `/api/jobs/${job.id}/clips/${clip.id}/video?v=${encodeURIComponent(clip.output_filename || "")}`
    : `/api/jobs/${job.id}/source`;

  if (els.previewVideo.dataset.activeSrc !== desiredSrc) {
    syncPreviewPlayer(false);
  }
}

function syncPreviewPlayer(autoSeek) {
  const job = state.currentJob;
  const clip = getSelectedClip();
  if (!job || !clip) return;

  const isRendered = clip.status === "rendered";
  state.isPreviewingRendered = isRendered;
  const desiredSrc = isRendered
    ? `/api/jobs/${job.id}/clips/${clip.id}/video?v=${encodeURIComponent(clip.output_filename || "")}`
    : `/api/jobs/${job.id}/source`;

  if (els.previewVideo.dataset.activeSrc !== desiredSrc) {
    els.previewVideo.dataset.activeSrc = desiredSrc;
    els.previewVideo.src = desiredSrc;
    els.previewVideo.load();
  }

  if (!isRendered && autoSeek) {
    const seek = () => {
      try {
        els.previewVideo.currentTime = clip.start_seconds;
      } catch (_) {}
    };
    if (els.previewVideo.readyState >= 1) {
      seek();
    } else {
      els.previewVideo.addEventListener("loadedmetadata", seek, { once: true });
    }
  }
}

// Loop within [start_seconds, end_seconds] when previewing the unrendered source video
els.previewVideo.addEventListener("timeupdate", () => {
  if (state.isPreviewingRendered) return;
  const clip = getSelectedClip();
  if (!clip) return;
  if (els.previewVideo.currentTime >= clip.end_seconds) {
    els.previewVideo.currentTime = clip.start_seconds;
  }
});

async function persistClipEdits() {
  const job = state.currentJob;
  const clip = getSelectedClip();
  if (!job || !clip) return;

  const start = parseFloat(els.trimStart.value);
  const end = parseFloat(els.trimEnd.value);
  if (Number.isNaN(start) || Number.isNaN(end) || end <= start + 0.5) {
    showToast("End time must be at least 0.5s after start time.");
    return;
  }

  try {
    const updated = await api(`/api/jobs/${job.id}/clips/${clip.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        start_seconds: start,
        end_seconds: end,
        crop_mode: els.cropModeSelect.value,
        suggested_caption: els.tiktokCaption.value,
      }),
    });
    const idx = job.clips.findIndex((c) => c.id === clip.id);
    if (idx !== -1) job.clips[idx] = updated;
    renderClipsList();
    renderSelectedClipInspector();
  } catch (err) {
    showToast(err.message);
  }
}

async function handleRenderClip() {
  const job = state.currentJob;
  const clip = getSelectedClip();
  if (!job || !clip) return;

  const start = parseFloat(els.trimStart.value);
  const end = parseFloat(els.trimEnd.value);

  try {
    const updated = await api(`/api/jobs/${job.id}/clips/${clip.id}/render`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        start_seconds: Number.isNaN(start) ? clip.start_seconds : start,
        end_seconds: Number.isNaN(end) ? clip.end_seconds : end,
        crop_mode: els.cropModeSelect.value,
      }),
    });
    const idx = job.clips.findIndex((c) => c.id === clip.id);
    if (idx !== -1) job.clips[idx] = updated;
    renderCurrentJob();
    startPolling(job.id);
    showToast("Rendering 9:16 TikTok clip...");
  } catch (err) {
    showToast(err.message);
  }
}

// Event bindings
els.urlForm.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const url = els.videoUrl.value.trim();
  if (!url) return;

  els.analyzeUrlBtn.disabled = true;
  try {
    const job = await api("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url,
        max_clips: parseInt(els.maxClips.value, 10) || 5,
        prompt_hint: els.promptHint.value.trim(),
      }),
    });
    els.videoUrl.value = "";
    state.currentJob = job;
    state.selectedClipId = null;
    renderCurrentJob();
    await loadJobs(false);
    startPolling(job.id);
  } catch (err) {
    showToast(err.message);
  } finally {
    els.analyzeUrlBtn.disabled = false;
  }
});

els.localVideoInput.addEventListener("change", async () => {
  const file = els.localVideoInput.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);
  formData.append("max_clips", els.maxClips.value || "5");
  formData.append("prompt_hint", els.promptHint.value.trim());

  showToast(`Uploading ${file.name}...`);
  try {
    const job = await api("/api/jobs/upload", {
      method: "POST",
      body: formData,
    });
    state.currentJob = job;
    state.selectedClipId = null;
    renderCurrentJob();
    await loadJobs(false);
    startPolling(job.id);
  } catch (err) {
    showToast(err.message);
  } finally {
    els.localVideoInput.value = "";
  }
});

document.querySelectorAll(".step-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const delta = parseFloat(btn.dataset.delta);
    const input = btn.dataset.target === "start" ? els.trimStart : els.trimEnd;
    const next = Math.max(0, (parseFloat(input.value) || 0) + delta);
    input.value = next.toFixed(1);
    persistClipEdits();
  });
});

els.trimStart.addEventListener("change", persistClipEdits);
els.trimEnd.addEventListener("change", persistClipEdits);
els.cropModeSelect.addEventListener("change", persistClipEdits);
els.tiktokCaption.addEventListener("blur", persistClipEdits);
els.renderClipBtn.addEventListener("click", handleRenderClip);

els.copyCaptionBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(els.tiktokCaption.value);
    showToast("Caption copied to clipboard");
  } catch (_) {
    showToast("Could not copy automatically — select & copy manually.");
  }
});

els.deleteJobBtn.addEventListener("click", async () => {
  if (!state.currentJob) return;
  try {
    await api(`/api/jobs/${state.currentJob.id}`, { method: "DELETE" });
    stopPolling();
    state.currentJob = null;
    state.selectedClipId = null;
    await loadJobs(true);
    renderCurrentJob();
    showToast("Project deleted");
  } catch (err) {
    showToast(err.message);
  }
});

function openDrawer() {
  els.historyDrawer.classList.remove("hidden");
}
function closeDrawer() {
  els.historyDrawer.classList.add("hidden");
}

els.toggleHistoryBtn.addEventListener("click", openDrawer);
els.closeDrawerBtn.addEventListener("click", closeDrawer);
els.drawerBackdrop.addEventListener("click", closeDrawer);

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Init
loadHealth();
loadJobs(true);
