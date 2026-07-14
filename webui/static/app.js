const state = {
  jobId: null,
  pollTimer: null,
  timerTimer: null,
  currentStatus: null,
  selectionLocked: false,
  renderLocked: false,
  lastStatus: null,
};

const el = (id) => document.getElementById(id);

const RUNNING_STATES = new Set(['downloading', 'uploading', 'selection_running', 'render_running']);

function escapeHtml(str) {
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function clampText(value, limit = 180) {
  const text = String(value || '').trim();
  if (text.length <= limit) return text;
  return `${text.slice(0, Math.max(0, limit - 1))}…`;
}

function formatTime(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return '0.0';
  return num.toFixed(1);
}

function formatElapsed(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function getElapsedText(job) {
  if (!job || !RUNNING_STATES.has(job.status) || !job.stage_started_at) return '';
  const started = Number(job.stage_started_at);
  if (!Number.isFinite(started)) return '';
  const elapsed = Math.max(0, Date.now() / 1000 - started);
  return `Running for ${formatElapsed(elapsed)}`;
}

function getProgressValue(status) {
  switch (status) {
    case 'idle':
      return 0;
    case 'queued':
      return 6;
    case 'downloading':
    case 'uploading':
      return 16;
    case 'selection_running':
      return 52;
    case 'selection_complete':
      return 72;
    case 'render_running':
      return 88;
    case 'complete':
      return 100;
    case 'error':
      return 100;
    default:
      return 8;
  }
}

function getTone(status) {
  if (status === 'error') return 'error';
  if (status === 'selection_complete' || status === 'complete') return 'success';
  if (RUNNING_STATES.has(status) || status === 'queued') return 'running';
  return 'idle';
}

function setStatus(status, message, meta = '') {
  el('statusText').textContent = status || 'Idle';
  el('statusMessage').textContent = message || '';
  el('statusMeta').textContent = meta || '';
  el('statusBadge').textContent = status || 'idle';
  el('statusBadge').dataset.status = status || 'idle';
}

function setStageState(id, mode) {
  const node = el(id);
  node.classList.remove('active', 'done');
  if (mode) node.classList.add(mode);
}

function updateStageTracker(job) {
  const status = job?.status || 'idle';

  setStageState(
    'stageInput',
    ['downloading', 'uploading'].includes(status)
      ? 'active'
      : ['selection_running', 'selection_complete', 'render_running', 'complete'].includes(status)
        ? 'done'
        : ''
  );
  setStageState(
    'stageSelection',
    status === 'selection_running'
      ? 'active'
      : ['selection_complete', 'render_running', 'complete'].includes(status)
        ? 'done'
        : ''
  );
  setStageState(
    'stageRender',
    status === 'render_running'
      ? 'active'
      : status === 'complete'
        ? 'done'
        : ''
  );
}

function updateStatusCard(job) {
  const status = job?.status || 'idle';
  const tone = getTone(status);
  const indicator = el('statusIndicator');
  const spinner = el('statusSpinner');
  const check = el('statusCheck');
  const errorMark = el('statusError');
  const idleMark = el('statusIdle');
  const progressFill = el('statusProgressFill');
  const timer = el('statusTimer');
  const panel = el('statusPanel');

  indicator.dataset.state = tone;
  panel.dataset.state = tone;

  spinner.classList.toggle('hidden', tone !== 'running');
  check.classList.toggle('hidden', tone !== 'success');
  errorMark.classList.toggle('hidden', tone !== 'error');
  idleMark.classList.toggle('hidden', tone !== 'idle');

  progressFill.style.width = `${getProgressValue(status)}%`;
  progressFill.classList.toggle('running', tone === 'running');
  progressFill.classList.toggle('success', tone === 'success');
  progressFill.classList.toggle('error', tone === 'error');

  const elapsedText = getElapsedText(job);
  if (elapsedText) {
    timer.textContent = elapsedText;
    timer.classList.remove('hidden');
  } else {
    timer.textContent = '';
    timer.classList.add('hidden');
  }

  panel.classList.toggle('is-running', tone === 'running');
  panel.classList.toggle('is-success', tone === 'success');
  panel.classList.toggle('is-error', tone === 'error');
}

function updateButtonLabelsAndLocks() {
  const job = state.currentStatus;
  const status = job?.status || 'idle';
  const mode = el('sourceType').value;
  const activeStartBtn = mode === 'url' ? el('startBtn') : el('startBtnUpload');
  const passiveStartBtn = mode === 'url' ? el('startBtnUpload') : el('startBtn');

  const selectionBusy =
    state.selectionLocked ||
    ['queued', 'downloading', 'uploading', 'selection_running', 'selection_complete', 'render_running', 'complete'].includes(status);
  const renderAvailable = status === 'selection_complete';
  const renderBusy = state.renderLocked || ['render_running', 'complete'].includes(status);

  activeStartBtn.disabled = selectionBusy;
  passiveStartBtn.disabled = true;

  const startLabel =
    ['downloading', 'uploading', 'selection_running'].includes(status) || state.selectionLocked
      ? 'Generating…'
      : ['selection_complete', 'render_running', 'complete'].includes(status)
        ? 'Highlights generated'
        : 'Generate highlights';

  el('startBtn').textContent = startLabel;
  el('startBtnUpload').textContent = startLabel;

  el('renderBtn').disabled = !renderAvailable || renderBusy;
  el('renderBtn').textContent =
    status === 'render_running' || state.renderLocked
      ? 'Rendering…'
      : status === 'complete'
        ? 'Rendered'
        : 'Start render';
}

function renderSelections(items) {
  const container = el('selectionsList');
  el('selectionCount').textContent = String(items.length);

  if (!items.length) {
    container.className = 'list empty';
    container.textContent = 'No selections yet.';
    return;
  }

  container.className = 'list';
  container.innerHTML = items.map((item, index) => {
    const start = formatTime(item.start);
    const end = formatTime(item.end);
    const windowLabel = item.window_id ?? index + 1;
    const score = item.hook_score ?? 0;
    return `
      <article class="selection-item">
        <div class="selection-index">${escapeHtml(windowLabel)}</div>
        <div class="selection-main">
          <div class="selection-topline">
            <span class="selection-time">${start}s → ${end}s</span>
            <span class="selection-score">Score ${escapeHtml(score)}</span>
          </div>
          <div class="selection-title">${escapeHtml(clampText(item.text, 180))}</div>
          <div class="selection-reason">${escapeHtml(clampText(item.reason, 170))}</div>
        </div>
        <div class="selection-side">
          <span class="selection-tag">Window ${escapeHtml(windowLabel)}</span>
        </div>
      </article>
    `;
  }).join('');
}

function renderClips(items) {
  const container = el('clipsList');
  el('clipCount').textContent = String(items.length);

  if (!items.length) {
    container.className = 'clips empty';
    container.textContent = 'No clips yet.';
    return;
  }

  container.className = 'clips';
  container.innerHTML = items.map((clip) => {
    const url = `/api/jobs/${state.jobId}/download/${encodeURIComponent(clip.name)}`;
    return `
      <article class="clip-card">
        <video controls playsinline preload="metadata" src="${url}"></video>
        <div class="clip-body">
          <div class="clip-name">${escapeHtml(clip.name)}</div>
          <div class="clip-meta-row">
            <span class="clip-size">${escapeHtml(clip.size_mb)} MB</span>
          </div>
          <div class="clip-actions">
            <a class="secondary-link" href="${url}">Download</a>
          </div>
        </div>
      </article>
    `;
  }).join('');
}

function focusPanel(id) {
  const node = el(id);
  if (!node) return;
  node.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function syncLiveTimer(job) {
  const shouldRun = job && RUNNING_STATES.has(job.status) && job.stage_started_at;
  if (shouldRun) {
    if (!state.timerTimer) {
      state.timerTimer = setInterval(() => {
        if (state.currentStatus) {
          const timer = el('statusTimer');
          const elapsedText = getElapsedText(state.currentStatus);
          if (elapsedText) {
            timer.textContent = elapsedText;
            timer.classList.remove('hidden');
          }
        }
      }, 1000);
    }
  } else if (state.timerTimer) {
    clearInterval(state.timerTimer);
    state.timerTimer = null;
  }
}

function updateUi(job) {
  state.currentStatus = job;
  setStatus(job.status, job.message, job.error ? `Error: ${job.error}` : '');

  const meta = [];
  if (job.source_value) meta.push(job.source_value);
  if (Array.isArray(job.selections) && job.selections.length) meta.push(`${job.selections.length} highlights`);
  if (Array.isArray(job.clips) && job.clips.length) meta.push(`${job.clips.length} clips`);
  if (meta.length) el('statusMeta').textContent = meta.join(' · ');

  updateStageTracker(job);
  updateStatusCard(job);
  renderSelections(job.selections || []);
  renderClips(job.clips || []);

  const selectionFileLink = el('selectionFileLink');
  if (job.work_dir) {
    selectionFileLink.classList.remove('hidden');
    selectionFileLink.href = `/api/jobs/${state.jobId}/selection-file`;
  } else {
    selectionFileLink.classList.add('hidden');
  }

  if (state.lastStatus !== job.status) {
    if (job.status === 'selection_complete' && state.lastStatus === 'selection_running') {
      setTimeout(() => focusPanel('highlightsPanel'), 150);
    }
    if (job.status === 'complete' && state.lastStatus === 'render_running') {
      setTimeout(() => focusPanel('clipsPanel'), 150);
    }
    if (['selection_running', 'render_running'].includes(job.status)) {
      setTimeout(() => focusPanel('statusPanel'), 100);
    }
  }

  state.lastStatus = job.status;
  syncLiveTimer(job);
  updateButtonLabelsAndLocks();
}

async function pollJob() {
  if (!state.jobId) return;
  const res = await fetch(`/api/jobs/${state.jobId}`);
  if (!res.ok) return;
  const job = await res.json();
  updateUi(job);

  if (job.status === 'complete' || job.status === 'error') {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function startPolling() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = setInterval(pollJob, 20000);
  pollJob();
}

function setMode(mode) {
  const isUrl = mode === 'url';
  el('sourceType').value = mode;
  el('urlBlock').classList.toggle('hidden', !isUrl);
  el('uploadBlock').classList.toggle('hidden', isUrl);

  document.querySelectorAll('.tab').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });

  updateButtonLabelsAndLocks();
}

document.querySelectorAll('.tab').forEach((btn) => {
  btn.addEventListener('click', () => setMode(btn.dataset.mode));
});

el('jobForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (state.selectionLocked) return;

  const mode = el('sourceType').value;
  const formData = new FormData();
  formData.append('source_type', mode);

  if (mode === 'url') {
    formData.append('source_url', el('sourceUrl').value.trim());
  } else {
    const file = el('uploadFile').files[0];
    if (!file) {
      alert('Choose a video file first.');
      return;
    }
    formData.append('upload', file);
  }

  state.selectionLocked = true;
  state.renderLocked = false;
  setStatus('starting', 'Submitting job...');
  updateButtonLabelsAndLocks();

  try {
    const res = await fetch('/api/jobs', { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || 'Failed to create job');
    }

    state.jobId = data.job_id;
    state.lastStatus = null;
    setStatus('queued', 'Job created. Waiting for input processing...');
    startPolling();
  } catch (err) {
    state.selectionLocked = false;
    state.currentStatus = null;
    setStatus('error', err.message, '');
    updateButtonLabelsAndLocks();
  }
});

el('renderBtn').addEventListener('click', async () => {
  if (!state.jobId || state.renderLocked) return;

  state.renderLocked = true;
  updateButtonLabelsAndLocks();

  try {
    const res = await fetch(`/api/jobs/${state.jobId}/render`, { method: 'POST' });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || 'Failed to start render');
    }
    setStatus('render_running', 'Rendering clips');
    startPolling();
  } catch (err) {
    state.renderLocked = false;
    setStatus('error', err.message, '');
    updateButtonLabelsAndLocks();
  }
});

setMode('url');
renderSelections([]);
renderClips([]);
updateButtonLabelsAndLocks();
