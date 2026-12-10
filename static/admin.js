const $ = id => document.getElementById(id);

const QUICK_SHADES = [
  { name: 'Classic Brown', hex: '#7A3E26' },
  { name: 'Deep Maroon', hex: '#6E1D2A' },
  { name: 'Emerald Green', hex: '#1F5C42' },
  { name: 'Royal Navy', hex: '#1C345E' },
  { name: 'Antique Gold', hex: '#B88A3E' },
  { name: 'Charcoal Black', hex: '#242629' },
  { name: 'Deep Teal', hex: '#1A6068' },
  { name: 'Plum Wine', hex: '#5B2347' },
  { name: 'Silver Grey', hex: '#7C858E' },
  { name: 'Ivory Cream', hex: '#D8CCB4' },
];

const state = {
  password: '',
  activeTab: 'uploads',
  uploads: [],
  embroideries: [],
  makhiColors: [],
  fabrics: [],
  headwear: [],
  sessions: [],
  config: null,
  counts: null,
  // Filters
  allKindFilter: 'all',
  embStatusFilter: 'all',
  fabricFilter: 'all',
  fabStatusFilter: 'all',
  hwKindFilter: 'all',
  hwStatusFilter: 'all',
  makhiStatusFilter: 'all',
  sessFilter: 'all',
  // Per-session preview state { [session_id]: { mode: 'dressed'|'original', side: 'front'|'back' } }
  sessViewState: {},
  // Active edit modal target
  editTarget: null,
  // In-flight submission locks
  busy: { emb: false, fab: false, hw: false, makhi: false, edit: false },
};

function toast(msg, isErr = false) {
  const t = $('toast');
  t.textContent = msg;
  t.className = 'toast show' + (isErr ? ' err' : '');
  clearTimeout(toast._tid);
  toast._tid = setTimeout(() => t.classList.remove('show'), 3600);
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}

function formatDate(ts) {
  if (!ts) return '';
  const d = new Date(ts * 1000);
  if (Number.isNaN(d.getTime())) return '';
  const now = new Date();
  const sameDay = d.toDateString() === now.toDateString();
  const timeStr = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  if (sameDay) return `Today · ${timeStr}`;
  const dateStr = d.toLocaleDateString([], { day: 'numeric', month: 'short' });
  return `${dateStr} · ${timeStr}`;
}

function formatBytes(bytes) {
  if (!bytes) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function prettyNameFromFile(filename) {
  const stem = String(filename || '').replace(/\.[^.]+$/, '');
  return stem.replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim().replace(/\b\w/g, c => c.toUpperCase()).slice(0, 80);
}

function sourceBadgeHtml(src) {
  const s = (src || 'admin').toLowerCase();
  if (s === 'studio' || s === 'kiosk') {
    return '<span class="src-badge studio">↗ From Studio</span>';
  }
  if (s === 'seed') {
    return '<span class="src-badge seed">★ Default</span>';
  }
  return '<span class="src-badge admin">⚙ Admin</span>';
}

async function apiJson(url, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (state.password) headers['X-Admin-Password'] = state.password;
  const res = await fetch(url, { ...opts, headers });
  const data = await res.json().catch(() => ({ detail: res.statusText }));
  if (!res.ok) {
    const msg = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail || 'Request failed');
    throw new Error(msg);
  }
  return data;
}

// ==================== AUTH / LOCK ====================

async function unlockWith(pw, silent = false) {
  state.password = pw;
  try {
    await apiJson('/api/gemini/admin/verify', { method: 'POST' });
    sessionStorage.setItem('bohra_admin_pw', pw);
    $('lock-screen').classList.add('hidden');
    $('admin-workspace').classList.remove('hidden');
    $('btn-refresh-all').classList.remove('hidden');
    $('btn-lock').classList.remove('hidden');
    $('top-api-pill').classList.remove('hidden');
    $('sync-time').classList.remove('hidden');
    $('login-err').textContent = '';
    await loadAll();
    if (!silent) toast('Admin panel unlocked');
  } catch (e) {
    state.password = '';
    sessionStorage.removeItem('bohra_admin_pw');
    if (!silent) $('login-err').textContent = e.message;
  }
}

$('login-form').onsubmit = async e => {
  e.preventDefault();
  $('btn-unlock').disabled = true;
  await unlockWith($('admin-password').value);
  $('btn-unlock').disabled = false;
};

$('btn-lock').onclick = () => {
  state.password = '';
  sessionStorage.removeItem('bohra_admin_pw');
  $('admin-password').value = '';
  $('admin-workspace').classList.add('hidden');
  $('btn-refresh-all').classList.add('hidden');
  $('btn-lock').classList.add('hidden');
  $('top-api-pill').classList.add('hidden');
  $('sync-time').classList.add('hidden');
  $('lock-screen').classList.remove('hidden');
  toast('Admin panel locked');
};

// ==================== TABS ====================

function switchTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll('.nav-tab').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === 'panel-' + tab));
  document.querySelectorAll('.stat-card').forEach(c => c.classList.toggle('active', c.dataset.tabJump === tab));
}

document.querySelectorAll('.nav-tab').forEach(b => {
  b.onclick = () => switchTab(b.dataset.tab);
});
document.querySelectorAll('.stat-card').forEach(c => {
  c.onclick = () => switchTab(c.dataset.tabJump);
});
document.querySelectorAll('[data-quick-tab]').forEach(b => {
  b.onclick = () => switchTab(b.dataset.quickTab);
});
$('top-api-pill').onclick = () => switchTab('settings');

// ==================== LIGHTBOX ====================

function openLightbox(url, title, subtitle = '', note = '') {
  if (!url) return;
  $('lb-img').src = url;
  $('lb-title').textContent = title || 'Preview';
  $('lb-sub').textContent = subtitle || '';
  $('lb-note').textContent = note || '';
  const dl = $('lb-download');
  dl.href = url;
  dl.download = (title || 'asset').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') + '.jpg';
  $('modal-lightbox').classList.add('open');
}

$('btn-close-lb').onclick = () => $('modal-lightbox').classList.remove('open');
$('modal-lightbox').onclick = e => {
  if (e.target === $('modal-lightbox')) $('modal-lightbox').classList.remove('open');
};

// ==================== EDIT MODAL ====================

function openEditModal(kind, item) {
  state.editTarget = { kind, id: item.id || item.session_id, item };
  const titleMap = {
    embroidery: 'Edit Embroidery Design',
    fabric: 'Edit Fabric Swatch',
    headwear: 'Edit Topi / Pagri / Pheta Design',
    makhi: 'Edit Makhi Thread Color',
    session: 'Rename Customer Look',
  };
  $('edit-modal-title').textContent = titleMap[kind] || 'Edit Item';
  $('edit-name').value = kind === 'session' ? (item.label || '') : (item.name || '');

  $('edit-placement-wrap').classList.toggle('hidden', kind !== 'embroidery');
  $('edit-category-wrap').classList.toggle('hidden', kind !== 'fabric');
  $('edit-hw-kind-wrap').classList.toggle('hidden', kind !== 'headwear');
  $('edit-hex-wrap').classList.toggle('hidden', kind !== 'makhi');
  $('edit-notes-wrap').classList.toggle('hidden', kind !== 'embroidery' && kind !== 'fabric' && kind !== 'headwear');
  $('edit-enabled-wrap').classList.toggle('hidden', kind === 'session');

  if (kind === 'embroidery') {
    $('edit-placement').value = item.placement || 'both';
    $('edit-notes').value = item.notes || '';
    $('edit-enabled').checked = !!item.enabled;
  } else if (kind === 'fabric') {
    $('edit-category').value = item.category || 'saya_kurta';
    $('edit-notes').value = item.notes || '';
    $('edit-enabled').checked = !!item.enabled;
  } else if (kind === 'headwear') {
    $('edit-hw-kind').value = item.kind || 'topi';
    $('edit-notes').value = item.notes || '';
    $('edit-enabled').checked = !!item.enabled;
  } else if (kind === 'makhi') {
    const hx = (item.hex || '#7A3E26').toUpperCase();
    $('edit-picker').value = hx;
    $('edit-hex').value = hx;
    $('edit-enabled').checked = !!item.enabled;
  }
  $('modal-edit').classList.add('open');
  setTimeout(() => $('edit-name').focus(), 40);
}

function closeEditModal() {
  $('modal-edit').classList.remove('open');
  state.editTarget = null;
}

$('btn-close-edit').onclick = closeEditModal;
$('btn-cancel-edit').onclick = closeEditModal;
$('modal-edit').onclick = e => {
  if (e.target === $('modal-edit')) closeEditModal();
};
$('edit-picker').oninput = e => { $('edit-hex').value = e.target.value.toUpperCase(); };
$('edit-hex').oninput = e => {
  const v = e.target.value.trim().toUpperCase();
  if (/^#[0-9A-F]{6}$/.test(v)) $('edit-picker').value = v;
};

$('form-edit').onsubmit = async e => {
  e.preventDefault();
  if (!state.editTarget || state.busy.edit) return;
  const { kind, id } = state.editTarget;
  const name = $('edit-name').value.trim();
  if (!name) return;

  state.busy.edit = true;
  $('btn-save-edit').disabled = true;
  $('btn-save-edit').textContent = 'Saving…';
  try {
    const fd = new FormData();
    if (kind === 'session') {
      fd.append('label', name);
      await apiJson(`/api/gemini/session/${id}/label`, { method: 'POST', body: fd });
      toast('Customer look renamed');
    } else if (kind === 'embroidery') {
      fd.append('name', name);
      fd.append('placement', $('edit-placement').value);
      fd.append('notes', $('edit-notes').value.trim());
      fd.append('enabled', String($('edit-enabled').checked));
      await apiJson(`/api/gemini/embroideries/${id}`, { method: 'PATCH', body: fd });
      toast('Embroidery updated');
    } else if (kind === 'fabric') {
      fd.append('name', name);
      fd.append('category', $('edit-category').value);
      fd.append('notes', $('edit-notes').value.trim());
      fd.append('enabled', String($('edit-enabled').checked));
      await apiJson(`/api/gemini/fabrics/${id}`, { method: 'PATCH', body: fd });
      toast('Fabric updated');
    } else if (kind === 'headwear') {
      fd.append('name', name);
      fd.append('kind', $('edit-hw-kind').value);
      fd.append('notes', $('edit-notes').value.trim());
      fd.append('enabled', String($('edit-enabled').checked));
      await apiJson(`/api/gemini/headwear/${id}`, { method: 'PATCH', body: fd });
      toast('Headwear design updated');
    } else if (kind === 'makhi') {
      const hx = $('edit-hex').value.trim().toUpperCase();
      if (!/^#[0-9A-F]{6}$/.test(hx)) {
        toast('Enter a valid hex code like #7A3E26', true);
        return;
      }
      fd.append('name', name);
      fd.append('hex', hx);
      fd.append('enabled', String($('edit-enabled').checked));
      await apiJson(`/api/gemini/makhi-colors/${id}`, { method: 'PATCH', body: fd });
      toast('Makhi color updated');
    }
    closeEditModal();
    await loadAll();
  } catch (err) {
    toast(err.message, true);
  } finally {
    state.busy.edit = false;
    $('btn-save-edit').disabled = false;
    $('btn-save-edit').textContent = 'Save Changes';
  }
};

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    closeEditModal();
    $('modal-lightbox').classList.remove('open');
  }
});

// ==================== DROPZONE HELPERS ====================

function wireDropzone({ zoneId, inputId, previewId, metaId, infoId, clearBtnId, nameInputId }) {
  const zone = $(zoneId);
  const input = $(inputId);
  const preview = $(previewId);
  const meta = $(metaId);
  const info = $(infoId);
  const clearBtn = $(clearBtnId);
  const nameInput = nameInputId ? $(nameInputId) : null;
  let prevUrl = null;

  function showFile(file) {
    if (prevUrl) {
      URL.revokeObjectURL(prevUrl);
      prevUrl = null;
    }
    if (!file) {
      preview.removeAttribute('src');
      zone.classList.remove('has-img');
      if (meta) meta.classList.remove('show');
      if (info) info.textContent = '';
      input.value = '';
      return;
    }
    prevUrl = URL.createObjectURL(file);
    preview.src = prevUrl;
    zone.classList.add('has-img');
    if (meta && info) {
      info.textContent = `${file.name} (${formatBytes(file.size)})`;
      meta.classList.add('show');
    }
    if (nameInput && !nameInput.value.trim()) {
      nameInput.value = prettyNameFromFile(file.name);
    }
  }

  input.onchange = () => showFile(input.files[0]);
  if (clearBtn) clearBtn.onclick = () => showFile(null);
  zone.ondragover = e => { e.preventDefault(); zone.classList.add('dragover'); };
  zone.ondragleave = () => zone.classList.remove('dragover');
  zone.ondrop = e => {
    e.preventDefault();
    zone.classList.remove('dragover');
    const f = e.dataTransfer.files?.[0];
    const isImg = f && ((f.type && f.type.startsWith('image/')) || /\.(webp|png|jpe?g|jfif|avif|heic|heif|gif|bmp|tiff?|ico)$/i.test(f.name || ''));
    if (isImg) {
      const dt = new DataTransfer();
      dt.items.add(f);
      input.files = dt.files;
      showFile(f);
    }
  };
  return { clear: () => showFile(null) };
}

const embDz = wireDropzone({
  zoneId: 'dz-emb',
  inputId: 'emb-file',
  previewId: 'emb-preview',
  metaId: 'dz-emb-meta',
  infoId: 'dz-emb-info',
  clearBtnId: 'dz-emb-clear',
  nameInputId: 'emb-name',
});
const fabDz = wireDropzone({
  zoneId: 'dz-fab',
  inputId: 'fab-file',
  previewId: 'fab-preview',
  metaId: 'dz-fab-meta',
  infoId: 'dz-fab-info',
  clearBtnId: 'dz-fab-clear',
  nameInputId: 'fab-name',
});
const hwDz = wireDropzone({
  zoneId: 'dz-hw',
  inputId: 'hw-file',
  previewId: 'hw-preview',
  metaId: 'dz-hw-meta',
  infoId: 'dz-hw-info',
  clearBtnId: 'dz-hw-clear',
  nameInputId: 'hw-name',
});

// ==================== STATS & LOAD ALL ====================

function updateStats() {
  const c = state.counts || {};
  const totalUploads = c.total_uploads ?? state.uploads.length;
  const embTotal = state.embroideries.length;
  const embActive = state.embroideries.filter(x => x.enabled).length;
  const fabTotal = state.fabrics.length;
  const fabActive = state.fabrics.filter(x => x.enabled).length;
  const hwTotal = state.headwear.length;
  const makhiTotal = state.makhiColors.length;
  const makhiActive = state.makhiColors.filter(x => x.enabled).length;
  const sessTotal = state.sessions.length;
  const sessReady = state.sessions.filter(x => x.has_dressed).length;

  $('stat-all-count').textContent = totalUploads;
  $('stat-all-sub').textContent = `${embTotal + fabTotal + hwTotal} catalogue · ${sessTotal} customer`;
  $('tc-all').textContent = totalUploads;

  $('stat-emb-count').textContent = embTotal;
  $('stat-emb-sub').textContent = `${embActive} visible in studio`;
  $('tc-emb').textContent = embTotal;

  $('stat-fab-count').textContent = fabTotal;
  $('stat-fab-sub').textContent = `${fabActive} visible in studio`;
  $('tc-fab').textContent = fabTotal;
  if ($('tc-hw')) $('tc-hw').textContent = hwTotal;

  $('stat-makhi-count').textContent = makhiTotal;
  $('stat-makhi-sub').textContent = `${makhiActive} visible in studio`;
  $('tc-makhi').textContent = makhiTotal;

  $('stat-sess-count').textContent = sessTotal;
  $('stat-sess-sub').textContent = `${sessReady} dressed ready`;
  $('tc-sess').textContent = sessTotal;

  if (state.config) {
    const pill = $('top-api-pill');
    pill.classList.toggle('ok', !!state.config.configured);
    $('top-api-text').textContent = state.config.configured
      ? `Studio AI Ready · ${state.config.model === 'gemini-3-pro-image' ? 'Pro HD' : 'Fast HD'}`
      : 'API Key Needed';
  }
}

async function loadAll(silent = false) {
  if (!state.password) return;
  try {
    const data = await apiJson('/api/gemini/admin/overview');
    state.counts = data.counts || null;
    state.uploads = data.uploads || [];
    state.embroideries = data.embroideries || [];
    state.fabrics = data.fabrics || [];
    state.headwear = data.headwear || [];
    state.makhiColors = data.makhi_colors || [];
    state.sessions = data.sessions || [];
    state.config = data.config || null;

    renderAllUploads();
    renderEmbroideries();
    renderFabrics();
    renderHeadwear();
    renderMakhiColors();
    renderSessions();
    renderSettings();
    updateStats();

    const now = new Date();
    $('sync-time').textContent = `Synced ${now.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}`;
  } catch (e) {
    if (!silent) throw e;
  }
}

$('btn-refresh-all').onclick = async () => {
  try {
    await loadAll();
    toast('Admin catalogue synced');
  } catch (e) {
    toast(e.message, true);
  }
};

// Auto-sync whenever user returns from Customer Studio tab!
window.addEventListener('focus', () => { if (state.password) loadAll(true); });
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && state.password) loadAll(true);
});

// ==================== TAB 0: ALL UPLOADS ====================

function renderAllUploads() {
  const q = ($('search-all').value || '').trim().toLowerCase();
  const list = state.uploads.filter(it => {
    const matchKind = state.allKindFilter === 'all' || it.kind === state.allKindFilter;
    const matchQ = !q
      || (it.name || '').toLowerCase().includes(q)
      || (it.subtitle || '').toLowerCase().includes(q)
      || (it.notes || '').toLowerCase().includes(q)
      || (it.kind_label || '').toLowerCase().includes(q);
    return matchKind && matchQ;
  });
  const grid = $('grid-all');
  if (!list.length) {
    grid.innerHTML = `<div class="empty-state"><strong>No uploads match this filter</strong>Upload embroideries, fabrics, or customer photos in Studio or Admin Panel — everything appears here automatically.</div>`;
    return;
  }
  grid.innerHTML = list.map(it => {
    const mediaCls = it.kind === 'embroidery'
      ? 'emb-media'
      : (it.kind === 'fabric' ? 'fabric-media' : 'portrait-media');
    const statusCls = it.kind === 'session' ? (it.enabled ? 'on' : 'warn') : (it.enabled ? 'on' : 'off');
    const statusTxt = it.kind === 'session'
      ? (it.enabled ? 'Dressed' : 'Original')
      : (it.enabled ? 'Visible' : 'Hidden');
    return `
      <div class="item-card ${it.enabled ? '' : 'hidden-item'}">
        <div class="item-media ${mediaCls}" data-lb-url="${esc(it.image_url)}" data-lb-title="${esc(it.name)}" data-lb-sub="${esc(it.kind_label + ' · ' + it.subtitle)}" data-lb-note="${esc(it.notes || formatDate(it.created_at))}">
          <img src="${esc(it.image_url)}" alt="${esc(it.name)}" loading="lazy">
          <span class="status-chip ${statusCls}">${statusTxt}</span>
          <span class="kind-pill">${esc(it.kind_label)}</span>
        </div>
        <div class="item-body">
          <div class="item-title">${esc(it.name)}</div>
          <div class="meta-badges">
            <span class="item-tag">${esc(it.subtitle)}</span>
            ${sourceBadgeHtml(it.uploaded_from)}
          </div>
          ${it.notes ? `<div class="item-note">${esc(it.notes)}</div>` : ''}
          ${it.created_at ? `<div class="item-time">${esc(formatDate(it.created_at))}</div>` : ''}
          <div class="item-actions">
            <button class="btn xs" data-jump-tab="${esc(it.tab)}">Manage →</button>
            ${it.kind === 'session' && it.enabled ? `<a class="btn xs primary" href="/?session=${esc(it.id)}">Open Studio</a>` : ''}
            ${it.kind !== 'master' ? `<button class="btn xs danger" data-all-del="${esc(it.kind)}" data-id="${esc(it.id)}" data-name="${esc(it.name)}">Delete</button>` : ''}
          </div>
        </div>
      </div>
    `;
  }).join('');

  wireLightboxTriggers(grid);
  grid.querySelectorAll('[data-jump-tab]').forEach(btn => {
    btn.onclick = () => switchTab(btn.dataset.jumpTab);
  });
  grid.querySelectorAll('[data-all-del]').forEach(btn => {
    btn.onclick = async () => {
      const kind = btn.dataset.allDel;
      const id = btn.dataset.id;
      const name = btn.dataset.name;
      if (!confirm(`Delete "${name}"?`)) return;
      try {
        if (kind === 'embroidery') await apiJson(`/api/gemini/embroideries/${id}`, { method: 'DELETE' });
        else if (kind === 'fabric') await apiJson(`/api/gemini/fabrics/${id}`, { method: 'DELETE' });
        else if (kind === 'headwear') await apiJson(`/api/gemini/headwear/${id}`, { method: 'DELETE' });
        else if (kind === 'session') await apiJson(`/api/gemini/session/${id}`, { method: 'DELETE' });
        await loadAll();
        toast(`Deleted "${name}"`);
      } catch (e) { toast(e.message, true); }
    };
  });
}

$('search-all').oninput = renderAllUploads;
$('all-filters').querySelectorAll('.fpill').forEach(b => {
  b.onclick = () => {
    state.allKindFilter = b.dataset.kind;
    $('all-filters').querySelectorAll('.fpill').forEach(x => x.classList.toggle('active', x === b));
    renderAllUploads();
  };
});

function wireLightboxTriggers(root) {
  root.querySelectorAll('[data-lb-url]').forEach(el => {
    el.onclick = e => {
      if (e.target.closest('button, a')) return;
      openLightbox(el.dataset.lbUrl, el.dataset.lbTitle, el.dataset.lbSub, el.dataset.lbNote);
    };
  });
}

// ==================== TAB 1: EMBROIDERY ====================

function renderEmbroideries() {
  const q = ($('search-emb').value || '').trim().toLowerCase();
  const list = state.embroideries.filter(it => {
    const matchStatus = state.embStatusFilter === 'all'
      || (state.embStatusFilter === 'visible' && it.enabled)
      || (state.embStatusFilter === 'hidden' && !it.enabled);
    const matchQ = !q || it.name.toLowerCase().includes(q) || (it.notes || '').toLowerCase().includes(q);
    return matchStatus && matchQ;
  });
  const grid = $('grid-emb');
  if (!list.length) {
    grid.innerHTML = `<div class="empty-state"><strong>No embroidery designs found</strong>Upload a collar strip or back Paan embroidery image on the left.</div>`;
    return;
  }
  grid.innerHTML = list.map(it => `
    <div class="item-card ${it.enabled ? '' : 'hidden-item'}">
      <div class="item-media emb-media" data-lb-url="${esc(it.image_url)}" data-lb-title="${esc(it.name)}" data-lb-sub="${esc(it.placement_label || 'Collar & Back Paan')}" data-lb-note="${esc(it.notes || formatDate(it.created_at))}">
        <img src="${esc(it.image_url)}" alt="${esc(it.name)}" loading="lazy">
        <span class="status-chip ${it.enabled ? 'on' : 'off'}">${it.enabled ? 'Visible' : 'Hidden'}</span>
      </div>
      <div class="item-body">
        <div class="item-title">${esc(it.name)}</div>
        <div class="meta-badges">
          <span class="item-tag">${esc(it.placement_label || 'Collar & Back Paan')}</span>
          ${sourceBadgeHtml(it.uploaded_from)}
        </div>
        ${it.notes ? `<div class="item-note">${esc(it.notes)}</div>` : ''}
        ${it.created_at ? `<div class="item-time">${esc(formatDate(it.created_at))}</div>` : ''}
        <div class="item-actions">
          <button class="btn xs" data-act="edit-emb" data-id="${esc(it.id)}">Edit</button>
          <button class="btn xs" data-act="toggle-emb" data-id="${esc(it.id)}" data-next="${!it.enabled}">
            ${it.enabled ? 'Hide' : 'Show'}
          </button>
          <button class="btn xs danger" data-act="del-emb" data-id="${esc(it.id)}" data-name="${esc(it.name)}">
            Delete
          </button>
        </div>
      </div>
    </div>
  `).join('');

  wireLightboxTriggers(grid);
  grid.querySelectorAll('[data-act="edit-emb"]').forEach(btn => {
    btn.onclick = () => {
      const item = state.embroideries.find(x => x.id === btn.dataset.id);
      if (item) openEditModal('embroidery', item);
    };
  });
  grid.querySelectorAll('[data-act="toggle-emb"]').forEach(btn => {
    btn.onclick = async () => {
      const fd = new FormData();
      fd.append('enabled', btn.dataset.next);
      try {
        await apiJson(`/api/gemini/embroideries/${btn.dataset.id}`, { method: 'PATCH', body: fd });
        await loadAll();
        toast(btn.dataset.next === 'true' ? 'Embroidery visible in Studio' : 'Embroidery hidden from Studio');
      } catch (e) { toast(e.message, true); }
    };
  });
  grid.querySelectorAll('[data-act="del-emb"]').forEach(btn => {
    btn.onclick = async () => {
      if (!confirm(`Delete embroidery "${btn.dataset.name}"?`)) return;
      try {
        await apiJson(`/api/gemini/embroideries/${btn.dataset.id}`, { method: 'DELETE' });
        await loadAll();
        toast('Embroidery deleted');
      } catch (e) { toast(e.message, true); }
    };
  });
}

$('search-emb').oninput = renderEmbroideries;
$('emb-status-filters').querySelectorAll('.fpill').forEach(b => {
  b.onclick = () => {
    state.embStatusFilter = b.dataset.status;
    $('emb-status-filters').querySelectorAll('.fpill').forEach(x => x.classList.toggle('active', x === b));
    renderEmbroideries();
  };
});

$('form-emb').onsubmit = async e => {
  e.preventDefault();
  if (state.busy.emb) return;
  const file = $('emb-file').files[0];
  const name = $('emb-name').value.trim();
  if (!file || !name) return;

  const fd = new FormData();
  fd.append('name', name);
  fd.append('placement', $('emb-placement').value);
  fd.append('notes', $('emb-notes').value.trim());
  fd.append('source', 'admin');
  fd.append('image', file);

  state.busy.emb = true;
  $('btn-emb-submit').disabled = true;
  $('btn-emb-submit').textContent = 'Uploading…';
  try {
    const res = await apiJson('/api/gemini/embroideries', { method: 'POST', body: fd });
    $('form-emb').reset();
    embDz.clear();
    await loadAll();
    toast(`Uploaded embroidery "${res.item.name}"`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    state.busy.emb = false;
    $('btn-emb-submit').disabled = false;
    $('btn-emb-submit').textContent = '＋ Upload Embroidery Design';
  }
};

// ==================== TAB 2: FABRICS ====================

function renderFabrics() {
  const q = ($('search-fab').value || '').trim().toLowerCase();
  const list = state.fabrics.filter(it => {
    const matchCat = state.fabricFilter === 'all' || it.category === state.fabricFilter;
    const matchStatus = state.fabStatusFilter === 'all'
      || (state.fabStatusFilter === 'visible' && it.enabled)
      || (state.fabStatusFilter === 'hidden' && !it.enabled);
    const matchQ = !q || it.name.toLowerCase().includes(q) || (it.notes || '').toLowerCase().includes(q);
    return matchCat && matchStatus && matchQ;
  });
  const grid = $('grid-fab');
  if (!list.length) {
    grid.innerHTML = `<div class="empty-state"><strong>No fabrics found</strong>Upload cotton, lawn, or linen swatch photos on the left so customers can try different fabrics.</div>`;
    return;
  }
  grid.innerHTML = list.map(it => `
    <div class="item-card ${it.enabled ? '' : 'hidden-item'}">
      <div class="item-media fabric-media" data-lb-url="${esc(it.image_url)}" data-lb-title="${esc(it.name)}" data-lb-sub="${esc(it.category_label || 'Full Kurta & Saya')}" data-lb-note="${esc(it.notes || formatDate(it.created_at))}">
        <img src="${esc(it.image_url)}" alt="${esc(it.name)}" loading="lazy">
        <span class="status-chip ${it.enabled ? 'on' : 'off'}">${it.enabled ? 'Visible' : 'Hidden'}</span>
      </div>
      <div class="item-body">
        <div class="item-title">${esc(it.name)}</div>
        <div class="meta-badges">
          <span class="item-tag">${esc(it.category_label || 'Full Kurta & Saya')}</span>
          ${sourceBadgeHtml(it.uploaded_from)}
        </div>
        ${it.notes ? `<div class="item-note">${esc(it.notes)}</div>` : ''}
        ${it.created_at ? `<div class="item-time">${esc(formatDate(it.created_at))}</div>` : ''}
        <div class="item-actions">
          <button class="btn xs" data-act="edit-fab" data-id="${esc(it.id)}">Edit</button>
          <button class="btn xs" data-act="toggle-fab" data-id="${esc(it.id)}" data-next="${!it.enabled}">
            ${it.enabled ? 'Hide' : 'Show'}
          </button>
          <button class="btn xs danger" data-act="del-fab" data-id="${esc(it.id)}" data-name="${esc(it.name)}">
            Delete
          </button>
        </div>
      </div>
    </div>
  `).join('');

  wireLightboxTriggers(grid);
  grid.querySelectorAll('[data-act="edit-fab"]').forEach(btn => {
    btn.onclick = () => {
      const item = state.fabrics.find(x => x.id === btn.dataset.id);
      if (item) openEditModal('fabric', item);
    };
  });
  grid.querySelectorAll('[data-act="toggle-fab"]').forEach(btn => {
    btn.onclick = async () => {
      const fd = new FormData();
      fd.append('enabled', btn.dataset.next);
      try {
        await apiJson(`/api/gemini/fabrics/${btn.dataset.id}`, { method: 'PATCH', body: fd });
        await loadAll();
        toast(btn.dataset.next === 'true' ? 'Fabric visible in Studio' : 'Fabric hidden from Studio');
      } catch (e) { toast(e.message, true); }
    };
  });
  grid.querySelectorAll('[data-act="del-fab"]').forEach(btn => {
    btn.onclick = async () => {
      if (!confirm(`Delete fabric "${btn.dataset.name}"?`)) return;
      try {
        await apiJson(`/api/gemini/fabrics/${btn.dataset.id}`, { method: 'DELETE' });
        await loadAll();
        toast('Fabric deleted');
      } catch (e) { toast(e.message, true); }
    };
  });
}

$('search-fab').oninput = renderFabrics;
$('fab-filters').querySelectorAll('.fpill').forEach(b => {
  b.onclick = () => {
    state.fabricFilter = b.dataset.cat;
    $('fab-filters').querySelectorAll('.fpill').forEach(x => x.classList.toggle('active', x === b));
    renderFabrics();
  };
});
$('fab-status-filters').querySelectorAll('.fpill').forEach(b => {
  b.onclick = () => {
    state.fabStatusFilter = b.dataset.status;
    $('fab-status-filters').querySelectorAll('.fpill').forEach(x => x.classList.toggle('active', x === b));
    renderFabrics();
  };
});

$('form-fab').onsubmit = async e => {
  e.preventDefault();
  if (state.busy.fab) return;
  const file = $('fab-file').files[0];
  const name = $('fab-name').value.trim();
  if (!file || !name) return;

  const fd = new FormData();
  fd.append('name', name);
  fd.append('category', $('fab-cat').value);
  fd.append('notes', $('fab-notes').value.trim());
  fd.append('source', 'admin');
  fd.append('image', file);

  state.busy.fab = true;
  $('btn-fab-submit').disabled = true;
  $('btn-fab-submit').textContent = 'Uploading…';
  try {
    const res = await apiJson('/api/gemini/fabrics', { method: 'POST', body: fd });
    $('form-fab').reset();
    fabDz.clear();
    await loadAll();
    toast(`Uploaded fabric "${res.item.name}"`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    state.busy.fab = false;
    $('btn-fab-submit').disabled = false;
    $('btn-fab-submit').textContent = '＋ Upload Fabric Swatch';
  }
};

// ==================== TAB 2B: TOPI & PAGRI DESIGNS ====================

function renderHeadwear() {
  const grid = $('grid-hw');
  if (!grid) return;
  const q = ($('search-hw').value || '').trim().toLowerCase();
  const list = state.headwear.filter(it => {
    const matchKind = state.hwKindFilter === 'all' || it.kind === state.hwKindFilter;
    const matchStatus = state.hwStatusFilter === 'all'
      || (state.hwStatusFilter === 'visible' && it.enabled)
      || (state.hwStatusFilter === 'hidden' && !it.enabled);
    const matchQ = !q || it.name.toLowerCase().includes(q) || (it.notes || '').toLowerCase().includes(q);
    return matchKind && matchStatus && matchQ;
  });
  if (!list.length) {
    grid.innerHTML = `<div class="empty-state"><strong>No Topi, Pagri, or Pheta designs yet</strong>Upload your Topi, Pagri, or Pheta design photos on the left so customers can choose them in the Studio.</div>`;
    return;
  }
  grid.innerHTML = list.map(it => `
    <div class="item-card ${it.enabled ? '' : 'hidden-item'}">
      <div class="item-media emb-media" data-lb-url="${esc(it.image_url)}" data-lb-title="${esc(it.name)}" data-lb-sub="${esc(it.kind_label || 'Topi Design')}" data-lb-note="${esc(it.notes || formatDate(it.created_at))}">
        <img src="${esc(it.image_url)}" alt="${esc(it.name)}" loading="lazy">
        <span class="status-chip ${it.enabled ? 'on' : 'off'}">${it.enabled ? 'Visible' : 'Hidden'}</span>
      </div>
      <div class="item-body">
        <div class="item-title">${esc(it.name)}</div>
        <div class="meta-badges">
          <span class="item-tag">${esc(it.kind_label || 'Topi Design')}</span>
          ${sourceBadgeHtml(it.uploaded_from)}
        </div>
        ${it.notes ? `<div class="item-note">${esc(it.notes)}</div>` : ''}
        ${it.created_at ? `<div class="item-time">${esc(formatDate(it.created_at))}</div>` : ''}
        <div class="item-actions">
          <button class="btn xs" data-act="edit-hw" data-id="${esc(it.id)}">Edit</button>
          <button class="btn xs" data-act="toggle-hw" data-id="${esc(it.id)}" data-next="${!it.enabled}">
            ${it.enabled ? 'Hide' : 'Show'}
          </button>
          <button class="btn xs danger" data-act="del-hw" data-id="${esc(it.id)}" data-name="${esc(it.name)}">
            Delete
          </button>
        </div>
      </div>
    </div>
  `).join('');

  wireLightboxTriggers(grid);
  grid.querySelectorAll('[data-act="edit-hw"]').forEach(btn => {
    btn.onclick = () => {
      const item = state.headwear.find(x => x.id === btn.dataset.id);
      if (item) openEditModal('headwear', item);
    };
  });
  grid.querySelectorAll('[data-act="toggle-hw"]').forEach(btn => {
    btn.onclick = async () => {
      const fd = new FormData();
      fd.append('enabled', btn.dataset.next);
      try {
        await apiJson(`/api/gemini/headwear/${btn.dataset.id}`, { method: 'PATCH', body: fd });
        await loadAll();
        toast(btn.dataset.next === 'true' ? 'Visible in Studio' : 'Hidden from Studio');
      } catch (e) { toast(e.message, true); }
    };
  });
  grid.querySelectorAll('[data-act="del-hw"]').forEach(btn => {
    btn.onclick = async () => {
      if (!confirm(`Delete "${btn.dataset.name}"?`)) return;
      try {
        await apiJson(`/api/gemini/headwear/${btn.dataset.id}`, { method: 'DELETE' });
        await loadAll();
        toast('Headwear design deleted');
      } catch (e) { toast(e.message, true); }
    };
  });
}

$('search-hw').oninput = renderHeadwear;
$('hw-kind-filters').querySelectorAll('.fpill').forEach(b => {
  b.onclick = () => {
    state.hwKindFilter = b.dataset.kind;
    $('hw-kind-filters').querySelectorAll('.fpill').forEach(x => x.classList.toggle('active', x === b));
    renderHeadwear();
  };
});
$('hw-status-filters').querySelectorAll('.fpill').forEach(b => {
  b.onclick = () => {
    state.hwStatusFilter = b.dataset.status;
    $('hw-status-filters').querySelectorAll('.fpill').forEach(x => x.classList.toggle('active', x === b));
    renderHeadwear();
  };
});

$('form-hw').onsubmit = async e => {
  e.preventDefault();
  if (state.busy.hw) return;
  const file = $('hw-file').files[0];
  const name = $('hw-name').value.trim();
  if (!file || !name) return;

  const fd = new FormData();
  fd.append('name', name);
  fd.append('kind', $('hw-kind').value);
  fd.append('notes', $('hw-notes').value.trim());
  fd.append('source', 'admin');
  fd.append('image', file);

  state.busy.hw = true;
  $('btn-hw-submit').disabled = true;
  $('btn-hw-submit').textContent = 'Uploading…';
  try {
    const res = await apiJson('/api/gemini/headwear', { method: 'POST', body: fd });
    $('form-hw').reset();
    hwDz.clear();
    await loadAll();
    toast(`Uploaded "${res.item.name}"`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    state.busy.hw = false;
    $('btn-hw-submit').disabled = false;
    $('btn-hw-submit').textContent = '＋ Upload Headwear Design';
  }
};

// ==================== TAB 3: MAKHI COLORS ====================

function updateMakhiPreview(hex, name) {
  const cleanHex = /^#[0-9A-Fa-f]{6}$/.test(hex) ? hex.toUpperCase() : '#7A3E26';
  $('makhi-live-circle').style.background = cleanHex;
  $('makhi-live-strip').style.setProperty('--makhi-c', cleanHex);
  $('makhi-live-hex').textContent = cleanHex;
  $('makhi-live-name').textContent = (name || '').trim() || 'New Makhi Thread';
}

$('makhi-picker').oninput = e => {
  const hx = e.target.value.toUpperCase();
  $('makhi-hex').value = hx;
  updateMakhiPreview(hx, $('makhi-name').value);
};
$('makhi-hex').oninput = e => {
  const v = e.target.value.trim().toUpperCase();
  if (/^#[0-9A-F]{6}$/.test(v)) {
    $('makhi-picker').value = v;
    updateMakhiPreview(v, $('makhi-name').value);
  }
};
$('makhi-name').oninput = e => {
  updateMakhiPreview($('makhi-picker').value, e.target.value);
};

$('makhi-quick-dots').innerHTML = QUICK_SHADES.map(s =>
  `<button type="button" class="qdot" style="background:${s.hex}" title="${esc(s.name)} (${s.hex})" data-hex="${s.hex}" data-name="${esc(s.name)}"></button>`
).join('');
$('makhi-quick-dots').querySelectorAll('.qdot').forEach(b => {
  b.onclick = () => {
    $('makhi-picker').value = b.dataset.hex;
    $('makhi-hex').value = b.dataset.hex;
    $('makhi-name').value = b.dataset.name;
    updateMakhiPreview(b.dataset.hex, b.dataset.name);
  };
});

function renderMakhiColors() {
  const q = ($('search-makhi').value || '').trim().toLowerCase();
  const list = state.makhiColors.filter(it => {
    const matchStatus = state.makhiStatusFilter === 'all'
      || (state.makhiStatusFilter === 'visible' && it.enabled)
      || (state.makhiStatusFilter === 'hidden' && !it.enabled);
    const matchQ = !q || it.name.toLowerCase().includes(q) || it.hex.toLowerCase().includes(q);
    return matchStatus && matchQ;
  });
  const grid = $('grid-makhi');
  if (!list.length) {
    grid.innerHTML = `<div class="empty-state"><strong>No Makhi colors found</strong>Add a Makhi thread color on the left or click Restore Defaults.</div>`;
    return;
  }
  grid.innerHTML = list.map(it => `
    <div class="makhi-card ${it.enabled ? '' : 'hidden-item'}">
      <div class="makhi-card-top">
        <span class="makhi-circle" style="background:${esc(it.hex)}"></span>
        <div class="makhi-card-info">
          <strong>${esc(it.name)}</strong>
          <code>${esc(it.hex)} · ${it.enabled ? 'Visible' : 'Hidden'}</code>
        </div>
      </div>
      <div class="makhi-fabric-bar" title="Simulated makhi stitch on white cloth">
        <div class="makhi-mini-line" style="background:repeating-linear-gradient(90deg,${esc(it.hex)} 0px,${esc(it.hex)} 7px,rgba(255,255,255,0.28) 7px,rgba(255,255,255,0.28) 9px)"></div>
      </div>
      <div class="item-actions" style="padding-top:2px">
        <button class="btn xs" data-act="edit-makhi" data-id="${esc(it.id)}">Edit</button>
        <button class="btn xs" data-act="toggle-makhi" data-id="${esc(it.id)}" data-next="${!it.enabled}">
          ${it.enabled ? 'Hide' : 'Show'}
        </button>
        <button class="btn xs danger" data-act="del-makhi" data-id="${esc(it.id)}" data-name="${esc(it.name)}">
          Delete
        </button>
      </div>
    </div>
  `).join('');

  grid.querySelectorAll('[data-act="edit-makhi"]').forEach(btn => {
    btn.onclick = () => {
      const item = state.makhiColors.find(x => x.id === btn.dataset.id);
      if (item) openEditModal('makhi', item);
    };
  });
  grid.querySelectorAll('[data-act="toggle-makhi"]').forEach(btn => {
    btn.onclick = async () => {
      const fd = new FormData();
      fd.append('enabled', btn.dataset.next);
      try {
        await apiJson(`/api/gemini/makhi-colors/${btn.dataset.id}`, { method: 'PATCH', body: fd });
        await loadAll();
        toast(btn.dataset.next === 'true' ? 'Makhi color shown in Studio' : 'Makhi color hidden');
      } catch (e) { toast(e.message, true); }
    };
  });
  grid.querySelectorAll('[data-act="del-makhi"]').forEach(btn => {
    btn.onclick = async () => {
      if (!confirm(`Delete Makhi color "${btn.dataset.name}"?`)) return;
      try {
        await apiJson(`/api/gemini/makhi-colors/${btn.dataset.id}`, { method: 'DELETE' });
        await loadAll();
        toast('Makhi color deleted');
      } catch (e) { toast(e.message, true); }
    };
  });
}

$('search-makhi').oninput = renderMakhiColors;
$('makhi-status-filters').querySelectorAll('.fpill').forEach(b => {
  b.onclick = () => {
    state.makhiStatusFilter = b.dataset.status;
    $('makhi-status-filters').querySelectorAll('.fpill').forEach(x => x.classList.toggle('active', x === b));
    renderMakhiColors();
  };
});

$('form-makhi').onsubmit = async e => {
  e.preventDefault();
  if (state.busy.makhi) return;
  const name = $('makhi-name').value.trim();
  const hex = $('makhi-hex').value.trim().toUpperCase();
  if (!name || !/^#[0-9A-F]{6}$/.test(hex)) {
    toast('Enter a valid color name and hex code like #7A3E26', true);
    return;
  }
  const fd = new FormData();
  fd.append('name', name);
  fd.append('hex', hex);
  fd.append('source', 'admin');
  state.busy.makhi = true;
  $('btn-makhi-submit').disabled = true;
  try {
    const res = await apiJson('/api/gemini/makhi-colors', { method: 'POST', body: fd });
    $('makhi-name').value = '';
    await loadAll();
    toast(res.duplicate ? `Makhi color "${res.item.name}" is already in palette` : `Added Makhi color "${res.item.name}"`);
  } catch (err) {
    toast(err.message, true);
  } finally {
    state.busy.makhi = false;
    $('btn-makhi-submit').disabled = false;
  }
};

$('btn-reset-makhi').onclick = async () => {
  if (!confirm('Restore the 15 default Bohra Makhi colors? Custom colors will be replaced.')) return;
  try {
    await apiJson('/api/gemini/makhi-colors/reset', { method: 'POST' });
    await loadAll();
    toast('Default Makhi color palette restored');
  } catch (e) { toast(e.message, true); }
};

// ==================== TAB 4: CUSTOMER UPLOADS & LOOKS ====================

function getSessionPreviewUrl(s) {
  const vs = state.sessViewState[s.session_id] || {
    mode: s.has_dressed ? 'dressed' : 'original',
    side: 'front',
  };
  const side = (vs.side === 'back' && s.has_back) ? 'back' : 'front';
  const mode = (vs.mode === 'dressed' && s.has_dressed) ? 'dressed' : 'original';
  if (mode === 'dressed') {
    return (s.latest_urls && s.latest_urls[side]) || (s.base_urls && s.base_urls[side]) || s.thumb_url;
  }
  return (s.original_urls && s.original_urls[side]) || s.thumb_url;
}

function renderSessions() {
  const q = ($('search-sess').value || '').trim().toLowerCase();
  const list = state.sessions.filter(s => {
    const matchF = state.sessFilter === 'all'
      || (state.sessFilter === 'ready' && s.has_dressed)
      || (state.sessFilter === 'incomplete' && !s.has_dressed);
    const st = s.saved_state || {};
    const matchQ = !q
      || (s.label || '').toLowerCase().includes(q)
      || (st.fabric_name || '').toLowerCase().includes(q)
      || (st.embroidery_name || '').toLowerCase().includes(q)
      || (st.makhi_color_name || '').toLowerCase().includes(q);
    return matchF && matchQ;
  });
  const grid = $('grid-sess');
  if (!list.length) {
    grid.innerHTML = `<div class="empty-state"><strong>No customer photos uploaded yet</strong>Whenever a customer uploads or captures Front/Back photos in the Customer Studio, they appear right here.</div>`;
    return;
  }
  grid.innerHTML = list.map(s => {
    const vs = state.sessViewState[s.session_id] || {
      mode: s.has_dressed ? 'dressed' : 'original',
      side: 'front',
    };
    const activeUrl = getSessionPreviewUrl(s);
    const st = s.saved_state || {};
    const viewsTxt = s.has_back ? 'Front + Back' : 'Front Only';
    return `
      <div class="item-card">
        <div class="item-media portrait-media" data-lb-url="${esc(activeUrl)}" data-lb-title="${esc(s.label)}" data-lb-sub="${esc(viewsTxt + ' · ' + (s.has_dressed ? 'Dressed Look' : 'Original Photo'))}" data-lb-note="${esc(formatDate(s.created_at))}">
          <img src="${esc(activeUrl)}" alt="${esc(s.label)}" loading="lazy">
          <span class="status-chip ${s.has_dressed ? 'on' : 'warn'}">${s.has_dressed ? 'Dressed Ready' : 'Original Only'}</span>
          <span class="kind-pill">${esc(viewsTxt)}</span>
          <div class="session-view-bar">
            ${s.has_dressed ? `<button type="button" class="sview-pill ${vs.mode === 'dressed' ? 'active' : ''}" data-sview="${esc(s.session_id)}" data-mode="dressed">Dressed</button>` : ''}
            ${s.original_urls && s.original_urls.front ? `<button type="button" class="sview-pill ${vs.mode === 'original' ? 'active' : ''}" data-sview="${esc(s.session_id)}" data-mode="original">Original</button>` : ''}
            ${s.has_back ? `<button type="button" class="sview-pill ${vs.side === 'front' ? 'active' : ''}" data-sside="${esc(s.session_id)}" data-side="front">Front</button><button type="button" class="sview-pill ${vs.side === 'back' ? 'active' : ''}" data-sside="${esc(s.session_id)}" data-side="back">Back</button>` : ''}
          </div>
        </div>
        <div class="item-body">
          <div class="item-title">${esc(s.label)}</div>
          <div class="meta-badges">
            <span class="item-tag">${esc(st.outfit_mode_label || 'Kurta & Saya')}</span>
            ${sourceBadgeHtml('studio')}
            ${s.render_count ? `<span class="item-tag">${s.render_count} render${s.render_count === 1 ? '' : 's'}</span>` : ''}
          </div>
          <div class="session-specs">
            <span>Length: <strong>${esc(st.outfit_mode === 'kurta_only' ? `Kurta ${st.kurta_length_label || 'Standard'}` : (st.outfit_mode === 'sherwani' ? `Sherwani ${st.saya_length_label || 'Standard'}` : `Kurta ${st.kurta_length_label || 'Standard'} · Saya ${st.saya_length_label || 'Standard'}`))}</strong></span>
            <span>Topi: <strong>${esc((st.topi_label || 'Keep Original') + (st.topi_item_name ? ' · ' + st.topi_item_name : ''))}</strong></span>
            <span>Fabric: <strong>${esc(st.fabric_name || 'Default White')}</strong></span>
            <span>Emb: <strong>${esc(st.embroidery_name || 'None')}</strong></span>
            <span>Makhi: <strong>${esc(st.makhi_color_name || 'Plain White')}</strong></span>
            <span>Bottom: <strong>${esc((st.izar_label || 'Keep My Pants') + (st.izar_fabric_id ? ' · ' + st.izar_fabric_name : ''))}</strong></span>
          </div>
          ${s.error ? `<div class="item-note" style="color:var(--err)">Note: ${esc(s.error)}</div>` : ''}
          ${s.created_at ? `<div class="item-time">${esc(formatDate(s.created_at))}</div>` : ''}
          <div class="item-actions">
            ${s.has_dressed ? `<a class="btn xs primary" href="/?session=${esc(s.session_id)}">Open in Studio</a>` : ''}
            <button class="btn xs" data-act="rename-sess" data-id="${esc(s.session_id)}">Rename</button>
            <a class="btn xs" href="${esc(activeUrl)}" download="${esc(s.label.toLowerCase().replace(/[^a-z0-9]+/g, '-'))}.png">⬇ Save</a>
            <button class="btn xs danger" data-act="del-sess" data-id="${esc(s.session_id)}" data-name="${esc(s.label)}">Delete</button>
          </div>
        </div>
      </div>
    `;
  }).join('');

  wireLightboxTriggers(grid);
  grid.querySelectorAll('[data-sview]').forEach(btn => {
    btn.onclick = e => {
      e.stopPropagation();
      const sid = btn.dataset.sview;
      const cur = state.sessViewState[sid] || { mode: 'dressed', side: 'front' };
      state.sessViewState[sid] = { ...cur, mode: btn.dataset.mode };
      renderSessions();
    };
  });
  grid.querySelectorAll('[data-sside]').forEach(btn => {
    btn.onclick = e => {
      e.stopPropagation();
      const sid = btn.dataset.sside;
      const s = state.sessions.find(x => x.session_id === sid);
      const cur = state.sessViewState[sid] || { mode: s?.has_dressed ? 'dressed' : 'original', side: 'front' };
      state.sessViewState[sid] = { ...cur, side: btn.dataset.side };
      renderSessions();
    };
  });
  grid.querySelectorAll('[data-act="rename-sess"]').forEach(btn => {
    btn.onclick = () => {
      const s = state.sessions.find(x => x.session_id === btn.dataset.id);
      if (s) openEditModal('session', s);
    };
  });
  grid.querySelectorAll('[data-act="del-sess"]').forEach(btn => {
    btn.onclick = async () => {
      if (!confirm(`Delete customer upload "${btn.dataset.name}" and all its renders?`)) return;
      try {
        await apiJson(`/api/gemini/session/${btn.dataset.id}`, { method: 'DELETE' });
        await loadAll();
        toast('Customer upload deleted');
      } catch (e) { toast(e.message, true); }
    };
  });
}

$('search-sess').oninput = renderSessions;
$('sess-filters').querySelectorAll('.fpill').forEach(b => {
  b.onclick = () => {
    state.sessFilter = b.dataset.filter;
    $('sess-filters').querySelectorAll('.fpill').forEach(x => x.classList.toggle('active', x === b));
    renderSessions();
  };
});

// ==================== TAB 5: MASTER OUTFIT, MAKHI REFS & API ====================

function setMasterSlotImg(imgId, emptyId, delBtnId, url) {
  const img = $(imgId);
  const empty = $(emptyId);
  const delBtn = delBtnId ? $(delBtnId) : null;
  if (url) {
    img.src = url;
    img.classList.add('has');
    if (empty) empty.classList.add('hidden');
    if (delBtn) delBtn.classList.remove('hidden');
  } else {
    img.removeAttribute('src');
    img.classList.remove('has');
    if (empty) empty.classList.remove('hidden');
    if (delBtn) delBtn.classList.add('hidden');
  }
}

function renderSettings() {
  const cfg = state.config;
  if (!cfg) return;
  $('adm-key-hint').textContent = cfg.configured
    ? `Saved key: ${cfg.masked_key} (leave blank to keep current key)`
    : 'No API key saved yet.';

  const sel = $('adm-model');
  sel.innerHTML = '';
  for (const m of cfg.models || []) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = m.label;
    sel.appendChild(opt);
  }
  sel.value = cfg.model;
  $('adm-size').value = cfg.image_size || '1K';

  setMasterSlotImg('adm-master-front', 'empty-master-front', null, cfg.master_front_url);
  setMasterSlotImg('adm-master-back', 'empty-master-back', 'btn-del-master-back', cfg.master_back_url);
  setMasterSlotImg('adm-kurta-front', 'empty-kurta-front', 'btn-del-kurta-front', cfg.master_kurta_front_url);
  setMasterSlotImg('adm-kurta-back', 'empty-kurta-back', 'btn-del-kurta-back', cfg.master_kurta_back_url);
  setMasterSlotImg('adm-sherwani-front', 'empty-sherwani-front', 'btn-del-sherwani-front', cfg.master_sherwani_front_url);
  setMasterSlotImg('adm-sherwani-back', 'empty-sherwani-back', 'btn-del-sherwani-back', cfg.master_sherwani_back_url);
  setMasterSlotImg('adm-makhi-front', 'empty-makhi-front', 'btn-del-makhi-front', cfg.makhi_ref_front_url);
  setMasterSlotImg('adm-makhi-back', 'empty-makhi-back', 'btn-del-makhi-back', cfg.makhi_ref_back_url);
  setMasterSlotImg('adm-hw-topi', 'empty-hw-topi', 'btn-del-hw-topi', cfg.headwear_topi_url);
  setMasterSlotImg('adm-hw-pagri', 'empty-hw-pagri', 'btn-del-hw-pagri', cfg.headwear_pagri_url);
  setMasterSlotImg('adm-hw-pheta', 'empty-hw-pheta', 'btn-del-hw-pheta', cfg.headwear_pheta_url);
  if ($('adm-hw-pheta-tab')) {
    setMasterSlotImg('adm-hw-pheta-tab', 'empty-hw-pheta-tab', null, cfg.headwear_pheta_url);
  }
}

document.querySelectorAll('[data-lb-slot]').forEach(wrap => {
  wrap.onclick = () => {
    const cfg = state.config;
    if (!cfg) return;
    const map = {
      front: ['Master Front Outfit (Kurta & Saya)', cfg.master_front_url],
      back: ['Master Back Outfit (Kurta & Saya)', cfg.master_back_url],
      kurta_front: ['Master Kurta Only (Front)', cfg.master_kurta_front_url],
      kurta_back: ['Master Kurta Only (Back)', cfg.master_kurta_back_url],
      sherwani_front: ['Master Sherwani (Front)', cfg.master_sherwani_front_url],
      sherwani_back: ['Master Sherwani (Back)', cfg.master_sherwani_back_url],
      makhi_front: ['Makhi Front Stitch Reference', cfg.makhi_ref_front_url],
      makhi_back: ['Makhi Back Stitch Reference', cfg.makhi_ref_back_url],
      headwear_topi: ['Topi Display Picture', cfg.headwear_topi_url],
      headwear_pagri: ['Pagri Display Picture', cfg.headwear_pagri_url],
      headwear_pheta: ['Pheta Display Picture', cfg.headwear_pheta_url],
    };
    const [title, url] = map[wrap.dataset.lbSlot] || [];
    if (url) openLightbox(url, title, 'Studio Master Reference');
  };
});

$('btn-adm-toggle-key').onclick = () => {
  const inp = $('adm-api-key');
  const show = inp.type === 'password';
  inp.type = show ? 'text' : 'password';
  $('btn-adm-toggle-key').textContent = show ? 'Hide' : 'Show';
};

$('btn-adm-save-cfg').onclick = async () => {
  const fd = new FormData();
  const k = $('adm-api-key').value.trim();
  if (k) fd.append('api_key', k);
  fd.append('model', $('adm-model').value);
  fd.append('image_size', $('adm-size').value);
  $('btn-adm-save-cfg').disabled = true;
  try {
    state.config = await apiJson('/api/gemini/config', { method: 'POST', body: fd });
    $('adm-api-key').value = '';
    renderSettings();
    updateStats();
    $('adm-cfg-msg').style.color = 'var(--ok)';
    $('adm-cfg-msg').textContent = 'Settings saved to .env';
    toast('AI studio settings saved');
  } catch (e) {
    $('adm-cfg-msg').style.color = 'var(--err)';
    $('adm-cfg-msg').textContent = e.message;
  } finally {
    $('btn-adm-save-cfg').disabled = false;
  }
};

$('btn-adm-test-cfg').onclick = async () => {
  const fd = new FormData();
  const k = $('adm-api-key').value.trim();
  if (k) fd.append('api_key', k);
  $('adm-cfg-msg').style.color = 'var(--muted)';
  $('adm-cfg-msg').textContent = 'Testing API connection…';
  $('btn-adm-test-cfg').disabled = true;
  try {
    const res = await apiJson('/api/gemini/test', { method: 'POST', body: fd });
    $('adm-cfg-msg').style.color = 'var(--ok)';
    $('adm-cfg-msg').textContent = `✓ ${res.reply}`;
  } catch (e) {
    $('adm-cfg-msg').style.color = 'var(--err)';
    $('adm-cfg-msg').textContent = e.message;
  } finally {
    $('btn-adm-test-cfg').disabled = false;
  }
};

async function uploadMaster(side, file) {
  if (!file) return;
  const fd = new FormData();
  fd.append('side', side);
  fd.append('image', file);
  try {
    await apiJson('/api/gemini/master-outfit', { method: 'POST', body: fd });
    await loadAll();
    toast('Reference image updated');
  } catch (e) {
    toast(e.message, true);
  }
}

async function deleteMaster(side, label) {
  if (!confirm(`Remove ${label}?`)) return;
  try {
    await apiJson(`/api/gemini/master-outfit/${side}`, { method: 'DELETE' });
    await loadAll();
    toast(`${label} removed`);
  } catch (e) {
    toast(e.message, true);
  }
}

$('btn-adm-master-front').onclick = () => $('file-adm-master-front').click();
$('btn-adm-master-back').onclick = () => $('file-adm-master-back').click();
$('btn-adm-kurta-front').onclick = () => $('file-adm-kurta-front').click();
$('btn-adm-kurta-back').onclick = () => $('file-adm-kurta-back').click();
$('btn-adm-sherwani-front').onclick = () => $('file-adm-sherwani-front').click();
$('btn-adm-sherwani-back').onclick = () => $('file-adm-sherwani-back').click();
$('btn-adm-makhi-front').onclick = () => $('file-adm-makhi-front').click();
$('btn-adm-makhi-back').onclick = () => $('file-adm-makhi-back').click();
$('btn-adm-hw-topi').onclick = () => $('file-adm-hw-topi').click();
$('btn-adm-hw-pagri').onclick = () => $('file-adm-hw-pagri').click();
$('btn-adm-hw-pheta').onclick = () => $('file-adm-hw-pheta').click();
if ($('btn-adm-hw-pheta-tab')) {
  $('btn-adm-hw-pheta-tab').onclick = () => $('file-adm-hw-pheta').click();
}

$('file-adm-master-front').onchange = e => { uploadMaster('front', e.target.files[0]); e.target.value = ''; };
$('file-adm-master-back').onchange = e => { uploadMaster('back', e.target.files[0]); e.target.value = ''; };
$('file-adm-kurta-front').onchange = e => { uploadMaster('kurta_front', e.target.files[0]); e.target.value = ''; };
$('file-adm-kurta-back').onchange = e => { uploadMaster('kurta_back', e.target.files[0]); e.target.value = ''; };
$('file-adm-sherwani-front').onchange = e => { uploadMaster('sherwani_front', e.target.files[0]); e.target.value = ''; };
$('file-adm-sherwani-back').onchange = e => { uploadMaster('sherwani_back', e.target.files[0]); e.target.value = ''; };
$('file-adm-makhi-front').onchange = e => { uploadMaster('makhi_front', e.target.files[0]); e.target.value = ''; };
$('file-adm-makhi-back').onchange = e => { uploadMaster('makhi_back', e.target.files[0]); e.target.value = ''; };
$('file-adm-hw-topi').onchange = e => { uploadMaster('headwear_topi', e.target.files[0]); e.target.value = ''; };
$('file-adm-hw-pagri').onchange = e => { uploadMaster('headwear_pagri', e.target.files[0]); e.target.value = ''; };
$('file-adm-hw-pheta').onchange = e => { uploadMaster('headwear_pheta', e.target.files[0]); e.target.value = ''; };

$('btn-del-master-back').onclick = () => deleteMaster('back', 'Master Back Outfit');
$('btn-del-kurta-front').onclick = () => deleteMaster('kurta_front', 'Master Kurta Front');
$('btn-del-kurta-back').onclick = () => deleteMaster('kurta_back', 'Master Kurta Back');
$('btn-del-sherwani-front').onclick = () => deleteMaster('sherwani_front', 'Master Sherwani Front');
$('btn-del-sherwani-back').onclick = () => deleteMaster('sherwani_back', 'Master Sherwani Back');
$('btn-del-makhi-front').onclick = () => deleteMaster('makhi_front', 'Makhi Front Reference');
$('btn-del-makhi-back').onclick = () => deleteMaster('makhi_back', 'Makhi Back Reference');
$('btn-del-hw-topi').onclick = () => deleteMaster('headwear_topi', 'Topi Reference');
$('btn-del-hw-pagri').onclick = () => deleteMaster('headwear_pagri', 'Pagri Reference');
$('btn-del-hw-pheta').onclick = () => deleteMaster('headwear_pheta', 'Pheta Reference');

// ==================== AUTO-UNLOCK IF SESSION ACTIVE ====================

(() => {
  const saved = sessionStorage.getItem('bohra_admin_pw');
  if (saved) unlockWith(saved, true);
})();
