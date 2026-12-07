const el = id => document.getElementById(id);
const statusText = el('settings-status');
const endpoint = '/ops/camera-settings';

async function request(options = {}, path = '') {
  const key = el('admin-key').value.trim();
  const response = await fetch(endpoint + path, {
    cache: 'no-store',
    ...options,
    headers: {'X-ANPR-Local-Settings': '1', ...(key && {'X-Site-Admin-Key': key}), ...options.headers},
  });
  const body = await response.json();
  if (!response.ok) {
    const error = new Error(typeof body.detail === 'string' ? body.detail : body.detail?.[0]?.msg || 'Check the settings fields.');
    error.status = response.status;
    throw error;
  }
  return body;
}

let activeIsapi;
let previewTimer;
let previewRequest;
function exportFields() {
  return {
    export_prefix: el('export-prefix').value.trim(),
    export_name_template: el('export-template').value.trim(),
    export_mode: el('export-mode').value,
    export_xml_format: el('export-format').value,
  };
}

function queuePreview() {
  clearTimeout(previewTimer);
  previewRequest?.abort();
  previewTimer = setTimeout(async () => {
    previewRequest = new AbortController();
    try {
      const preview = await request({
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(exportFields()), signal: previewRequest.signal,
      }, '/preview-export');
      el('export-preview').textContent = [preview.image_filename, preview.xml_filename].filter(Boolean).join(' · ');
    } catch (error) {
      if (error.name !== 'AbortError') el('export-preview').textContent = error.message;
    }
  }, 200);
}

for (const id of ['export-prefix', 'export-template', 'export-mode', 'export-format']) {
  el(id).addEventListener('input', queuePreview);
}

el('use-camera-format').addEventListener('click', () => {
  el('export-format').value = 'camera';
  el('export-template').value = '{prefix}_{timestamp}_{plate}';
  queuePreview();
});

el('copy-isapi').addEventListener('click', async () => {
  const {version, host_ip, host_port, host_url, heartbeat_interval_s,
    uploaded_picture_type, authentication_mode} = activeIsapi;
  try {
    await navigator.clipboard.writeText([
      `Version: ${version}`, `Host IP Address/Domain Name: ${host_ip}`, `Host Port: ${host_port}`,
      `Host URL: ${host_url}`, `Heartbeat Interval: ${heartbeat_interval_s}`,
      `Uploaded Picture Type: ${uploaded_picture_type}`, `Authentication Mode: ${authentication_mode}`,
      'Platform Response Verification: Off',
    ].join('\n'));
    statusText.textContent = 'Saved camera settings copied.';
  } catch {
    el('isapi-host-url').select();
    statusText.textContent = 'Copy the selected Host URL manually.';
  }
});

function show(settings) {
  const values = settings.overrides;
  el('public-host').value = values.public_host;
  el('public-host').placeholder = settings.effective.host || 'Receiver IP or DNS name';
  el('public-port').value = values.public_port ?? '';
  el('public-port').placeholder = settings.effective.port;
  el('transport').value = values.transport ?? '';
  el('bridge-alias').value = values.bridge_alias;
  activeIsapi = settings.isapi2;
  el('isapi-enabled').checked = activeIsapi.enabled;
  el('isapi-alias').value = values.isapi_alias ? `/${values.isapi_alias}` : '';
  el('heartbeat').value = values.isapi_heartbeat_s;
  el('picture-type').value = values.isapi_picture_type;
  el('isapi-host-url').value = activeIsapi.host_url || '';
  el('isapi-host-url').placeholder = activeIsapi.host_url ? '' : 'Set CAMERA_ISAPI_TOKEN on the service';
  el('copy-isapi').disabled = !activeIsapi.enabled || !activeIsapi.host_url;
  el('export-prefix').value = values.export_prefix;
  el('export-template').value = values.export_name_template;
  el('export-mode').value = values.export_mode;
  el('export-format').value = values.export_xml_format;
  el('new-camera-key').value = '';
  el('bridge-url').textContent = settings.effective.bridge_url ?? settings.effective.bridge_path;
  el('editable').hidden = false;
  el('destination').hidden = false;
  queuePreview();
}

async function loadSettings() {
  try {
    show(await request());
    el('unlock').hidden = true;
    statusText.className = 'status-good';
    statusText.textContent = 'Camera settings loaded.';
  } catch (error) {
    el('editable').hidden = true;
    el('destination').hidden = true;
    statusText.className = 'status-bad';
    const needsKey = error.status === 401;
    el('unlock').hidden = !needsKey;
    statusText.textContent = needsKey && !el('admin-key').value
      ? 'Use the site administrator key when accessing settings from another device.'
      : error.message;
  }
}

el('unlock').addEventListener('submit', event => {
  event.preventDefault();
  loadSettings();
});

el('save-settings').addEventListener('submit', async event => {
  event.preventDefault();
  const button = el('save-button');
  const saveStatus = el('save-status');
  button.disabled = true;
  saveStatus.textContent = '';
  const cameraKey = el('new-camera-key').value.trim();
  try {
    show(await request({
      method: 'PUT',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        public_host: el('public-host').value.trim(),
        public_port: el('public-port').value ? Number(el('public-port').value) : null,
        transport: el('transport').value || null,
        bridge_alias: el('bridge-alias').value.trim(),
        isapi_enabled: el('isapi-enabled').checked,
        isapi_alias: el('isapi-alias').value.trim().replace(/^\//, ''),
        isapi_heartbeat_s: Number(el('heartbeat').value),
        isapi_picture_type: el('picture-type').value,
        ...exportFields(),
        camera_key: cameraKey || null,
      }),
    }));
    saveStatus.className = 'status-good';
    saveStatus.textContent = cameraKey ? 'Settings saved. Update clients to use the new camera API key.' : 'Settings saved.';
  } catch (error) {
    saveStatus.className = 'status-bad';
    saveStatus.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

loadSettings();
