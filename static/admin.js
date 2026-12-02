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
  activeTab: 'embroidery',
  embroideries: [],
  makhiColors: [],
  fabrics: [],
  config: null,
  fabricFilter: 'all',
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

// ==================== DROPZONE HELPERS ====================

function wireDropzone(zoneId, inputId, previewId) {
  const zone = $(zoneId);
  const input = $(inputId);
  const preview = $(previewId);
  let prevUrl = null;

  function showFile(file) {
    if (prevUrl) URL.revokeObjectURL(prevUrl);
    if (!file) {
      preview.removeAttribute('src');
      zone.classList.remove('has-img');
      return;
    }
    prevUrl = URL.createObjectURL(file);
    preview.src = prevUrl;
    zone.classList.add('has-img');
  }

  input.onchange = () => showFile(input.files[0]);
  zone.ondragover = e => { e.preventDefault(); zone.classList.add('dragover'); };
  zone.ondragleave = () => zone.classList.remove('dragover');
  zone.ondrop = e => {
    e.preventDefault();
    zone.classList.remove('dragover');
    const f = e.dataTransfer.files?.[0];
    if (f && f.type.startsWith('image/')) {
      const dt = new DataTransfer();
      dt.items.add(f);
      input.files = dt.files;
      showFile(f);
    }
  };
  return { clear: () => showFile(null) };
}

const embDz = wireDropzone('dz-emb', 'emb-file', 'emb-preview');
const fabDz = wireDropzone('dz-fab', 'fab-file', 'fab-preview');

// ==================== STATS & LOAD ALL ====================

function updateStats() {
  const embActive = state.embroideries.filter(x => x.enabled).length;
  const makhiActive = state.makhiColors.filter(x => x.enabled).length;
  const fabActive = state.fabrics.filter(x => x.enabled).length;

  $('stat-emb-count').textContent = state.embroideries.length;
  $('stat-emb-sub').textContent = `${embActive} visible in studio`;
  $('tc-emb').textContent = state.embroideries.length;

  $('stat-makhi-count').textContent = state.makhiColors.length;
  $('stat-makhi-sub').textContent = `${makhiActive} visible in studio`;
  $('tc-makhi').textContent = state.makhiColors.length;

  $('stat-fab-count').textContent = state.fabrics.length;
  $('stat-fab-sub').textContent = `${fabActive} visible in studio`;
  $('tc-fab').textContent = state.fabrics.length;

  if (state.config) {
    $('stat-api-status').textContent = state.config.configured ? 'API Ready' : 'Key Needed';
    const mf = state.config.has_master_front ? 'Front ✓' : 'Front missing';
    const mb = state.config.has_master_back ? 'Back ✓' : 'Back optional';
    $('stat-master-sub').textContent = `${mf} · ${mb}`;
  }
}

async function loadAll() {
  const [embData, makhiData, fabData, cfg] = await Promise.all([
    apiJson('/api/gemini/embroideries?all=true'),
    apiJson('/api/gemini/makhi-colors?all=true'),
    apiJson('/api/gemini/fabrics?all=true'),
    apiJson('/api/gemini/config'),
  ]);
  state.embroideries = embData.items || [];
  state.makhiColors = makhiData.items || [];
  state.fabrics = fabData.items || [];
  state.config = cfg;

  renderEmbroideries();
  renderMakhiColors();
  renderFabrics();
  renderSettings();
  updateStats();
}

$('btn-refresh-all').onclick = async () => {
  try {
    await loadAll();
    toast('Catalogue refreshed');
  } catch (e) {
    toast(e.message, true);
  }
};

// ==================== TAB 1: EMBROIDERY ====================

function renderEmbroideries() {
  const q = ($('search-emb').value || '').trim().toLowerCase();
  const list = state.embroideries.filter(it =>
    !q || it.name.toLowerCase().includes(q) || (it.notes || '').toLowerCase().includes(q)
  );
  const grid = $('grid-emb');
  if (!list.length) {
    grid.innerHTML = `<div class="empty-state"><strong>No embroidery designs found</strong>Upload a collar strip or back Paan embroidery image on the left.</div>`;
    return;
  }
  grid.innerHTML = list.map(it => `
    <div class="item-card ${it.enabled ? '' : 'hidden-item'}">
      <div class="item-media emb-media">
        <img src="${esc(it.image_url)}" alt="${esc(it.name)}" loading="lazy">
        <span class="status-chip ${it.enabled ? 'on' : 'off'}">${it.enabled ? 'Visible' : 'Hidden'}</span>
      </div>
      <div class="item-body">
        <div class="item-title">${esc(it.name)}</div>
        <span class="item-tag">${esc(it.placement_label || 'Collar, Cuffs & Back Paan')}</span>
        ${it.notes ? `<div class="item-note">${esc(it.notes)}</div>` : ''}
        <div class="item-actions">
          <button class="btn sm" data-act="toggle-emb" data-id="${esc(it.id)}" data-next="${!it.enabled}">
            ${it.enabled ? 'Hide' : 'Show'}
          </button>
          <button class="btn sm danger" data-act="del-emb" data-id="${esc(it.id)}" data-name="${esc(it.name)}">
            Delete
          </button>
        </div>
      </div>
    </div>
  `).join('');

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

$('form-emb').onsubmit = async e => {
  e.preventDefault();
  const file = $('emb-file').files[0];
  const name = $('emb-name').value.trim();
  if (!file || !name) return;

  const fd = new FormData();
  fd.append('name', name);
  fd.append('placement', $('emb-placement').value);
  fd.append('notes', $('emb-notes').value.trim());
  fd.append('image', file);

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
    $('btn-emb-submit').disabled = false;
    $('btn-emb-submit').textContent = '＋ Upload Embroidery Design';
  }
};

// ==================== TAB 2: MAKHI COLORS ====================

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
  const list = state.makhiColors.filter(it =>
    !q || it.name.toLowerCase().includes(q) || it.hex.toLowerCase().includes(q)
  );
  const grid = $('grid-makhi');
  if (!list.length) {
    grid.innerHTML = `<div class="empty-state"><strong>No Makhi colors yet</strong>Add a Makhi thread color on the left or click Restore Defaults.</div>`;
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
        <button class="btn sm" data-act="toggle-makhi" data-id="${esc(it.id)}" data-next="${!it.enabled}">
          ${it.enabled ? 'Hide' : 'Show'}
        </button>
        <button class="btn sm danger" data-act="del-makhi" data-id="${esc(it.id)}" data-name="${esc(it.name)}">
          Delete
        </button>
      </div>
    </div>
  `).join('');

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

$('form-makhi').onsubmit = async e => {
  e.preventDefault();
  const name = $('makhi-name').value.trim();
  const hex = $('makhi-hex').value.trim().toUpperCase();
  if (!name || !/^#[0-9A-F]{6}$/.test(hex)) {
    toast('Enter a valid color name and hex code like #7A3E26', true);
    return;
  }
  const fd = new FormData();
  fd.append('name', name);
  fd.append('hex', hex);
  $('btn-makhi-submit').disabled = true;
  try {
    const res = await apiJson('/api/gemini/makhi-colors', { method: 'POST', body: fd });
    $('makhi-name').value = '';
    await loadAll();
    toast(`Added Makhi color "${res.item.name}"`);
  } catch (err) {
    toast(err.message, true);
  } finally {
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

// ==================== TAB 3: FABRICS ====================

function renderFabrics() {
  const q = ($('search-fab').value || '').trim().toLowerCase();
  const list = state.fabrics.filter(it => {
    const matchCat = state.fabricFilter === 'all' || it.category === state.fabricFilter;
    const matchQ = !q || it.name.toLowerCase().includes(q) || (it.notes || '').toLowerCase().includes(q);
    return matchCat && matchQ;
  });
  const grid = $('grid-fab');
  if (!list.length) {
    grid.innerHTML = `<div class="empty-state"><strong>No fabrics uploaded yet</strong>Upload cotton, lawn, or linen swatch photos on the left so customers can try different fabrics.</div>`;
    return;
  }
  grid.innerHTML = list.map(it => `
    <div class="item-card ${it.enabled ? '' : 'hidden-item'}">
      <div class="item-media fabric-media">
        <img src="${esc(it.image_url)}" alt="${esc(it.name)}" loading="lazy">
        <span class="status-chip ${it.enabled ? 'on' : 'off'}">${it.enabled ? 'Visible' : 'Hidden'}</span>
      </div>
      <div class="item-body">
        <div class="item-title">${esc(it.name)}</div>
        <span class="item-tag">${esc(it.category_label || 'Full Kurta & Saya')}</span>
        ${it.notes ? `<div class="item-note">${esc(it.notes)}</div>` : ''}
        <div class="item-actions">
          <button class="btn sm" data-act="toggle-fab" data-id="${esc(it.id)}" data-next="${!it.enabled}">
            ${it.enabled ? 'Hide' : 'Show'}
          </button>
          <button class="btn sm danger" data-act="del-fab" data-id="${esc(it.id)}" data-name="${esc(it.name)}">
            Delete
          </button>
        </div>
      </div>
    </div>
  `).join('');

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

$('form-fab').onsubmit = async e => {
  e.preventDefault();
  const file = $('fab-file').files[0];
  const name = $('fab-name').value.trim();
  if (!file || !name) return;

  const fd = new FormData();
  fd.append('name', name);
  fd.append('category', $('fab-cat').value);
  fd.append('notes', $('fab-notes').value.trim());
  fd.append('image', file);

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
    $('btn-fab-submit').disabled = false;
    $('btn-fab-submit').textContent = '＋ Upload Fabric Swatch';
  }
};

// ==================== TAB 4: MASTER OUTFIT & API ====================

function renderSettings() {
  const cfg = state.config;
  if (!cfg) return;
  $('adm-key-hint').textContent = cfg.configured
    ? `Saved key: ${cfg.masked_key} (leave blank to keep current key)`
    : 'No Gemini API key saved yet.';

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

  if (cfg.master_front_url) $('adm-master-front').src = cfg.master_front_url;
  else $('adm-master-front').removeAttribute('src');

  if (cfg.master_back_url) $('adm-master-back').src = cfg.master_back_url;
  else $('adm-master-back').removeAttribute('src');
}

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
    $('adm-cfg-msg').style.color = '#8ee5b6';
    $('adm-cfg-msg').textContent = 'Settings saved to .env';
    toast('Gemini settings saved');
  } catch (e) {
    $('adm-cfg-msg').style.color = '#ffb8b5';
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
  $('adm-cfg-msg').textContent = 'Testing Gemini API connection…';
  $('btn-adm-test-cfg').disabled = true;
  try {
    const res = await apiJson('/api/gemini/test', { method: 'POST', body: fd });
    $('adm-cfg-msg').style.color = '#8ee5b6';
    $('adm-cfg-msg').textContent = `✓ ${res.reply}`;
  } catch (e) {
    $('adm-cfg-msg').style.color = '#ffb8b5';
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
    toast(`Master ${side} outfit updated`);
  } catch (e) {
    toast(e.message, true);
  }
}

$('btn-adm-master-front').onclick = () => $('file-adm-master-front').click();
$('btn-adm-master-back').onclick = () => $('file-adm-master-back').click();
$('file-adm-master-front').onchange = e => { uploadMaster('front', e.target.files[0]); e.target.value = ''; };
$('file-adm-master-back').onchange = e => { uploadMaster('back', e.target.files[0]); e.target.value = ''; };

// ==================== AUTO-UNLOCK IF SESSION ACTIVE ====================

(() => {
  const saved = sessionStorage.getItem('bohra_admin_pw');
  if (saved) unlockWith(saved, true);
})();
