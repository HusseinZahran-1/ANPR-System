const el = id => document.getElementById(id);
const endpoint = '/ops/export-settings';
let previewTimer;
let previewRequest;

async function request(method = 'GET', path = '', payload, signal) {
  const key = el('admin-key').value.trim();
  const timeout = AbortSignal.timeout(8000);
  const response = await fetch(endpoint + path, {
    method, cache: 'no-store',
    signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    headers: {'X-ANPR-Local-Settings': '1', 'Content-Type': 'application/json',
      ...(key && {'X-Site-Admin-Key': key})},
    body: payload === undefined ? undefined : JSON.stringify(payload),
  });
  const result = await response.json();
  if (!response.ok) {
    const details = typeof result.detail === 'string' ? result.detail : result.detail?.[0]?.msg;
    throw Object.assign(new Error(details || 'Check the export settings.'), {status: response.status});
  }
  return result;
}

function fields() {
  return {export_folder: el('export-folder').value.trim(), export_prefix: el('export-prefix').value.trim(),
    export_name_template: el('export-template').value.trim(), export_mode: el('export-mode').value,
    export_xml_format: el('export-format').value};
}

function status(message, failed = false) {
  const output = el('save-status');
  output.textContent = message;
  output.className = failed ? 'status-bad' : 'status-good';
}

function preview() {
  clearTimeout(previewTimer);
  previewRequest?.abort();
  previewTimer = setTimeout(async () => {
    previewRequest = new AbortController();
    try {
      const result = await request('POST', '/preview', fields(), previewRequest.signal);
      el('export-preview').textContent = [result.image_filename, result.xml_filename].filter(Boolean).join(' · ');
    } catch (error) {
      if (error.name !== 'AbortError') el('export-preview').textContent = error.message;
    }
  }, 200);
}

function show({settings, effective_folder}) {
  el('export-folder').value = settings.export_folder;
  el('active-folder').value = effective_folder;
  el('export-prefix').value = settings.export_prefix;
  el('export-template').value = settings.export_name_template;
  el('export-mode').value = settings.export_mode;
  el('export-format').value = settings.export_xml_format;
  el('unlock').hidden = true;
  el('destination-fields').disabled = false;
  el('file-fields').disabled = false;
  el('save-button').disabled = false;
  preview();
}

async function load() {
  el('retry-button').hidden = true;
  status('Loading export settings…');
  try {
    show(await request());
    status('');
  } catch (error) {
    el('unlock').hidden = error.status !== 401;
    el('retry-button').hidden = error.status === 401;
    status(error.status === 401 && !el('admin-key').value ? 'Open from localhost or enter the site administrator key.' :
      error.name === 'TimeoutError' ? 'The ANPR service did not respond. Try again.' : error.message, true);
  }
}

for (const id of ['export-mode', 'export-format', 'export-prefix', 'export-template']) {
  el(id).addEventListener('input', preview);
}
el('use-ftp-template').addEventListener('click', () => {
  el('export-format').value = 'camera';
  el('export-template').value = '{prefix}_{timestamp}_{plate}';
  preview();
});
el('copy-folder').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(el('active-folder').value);
    status('Folder path copied.');
  } catch {
    el('active-folder').select();
    status('Copy the selected folder path.');
  }
});
el('retry-button').addEventListener('click', load);
el('unlock').addEventListener('submit', event => { event.preventDefault(); load(); });
el('export-form').addEventListener('submit', async event => {
  event.preventDefault();
  el('save-button').disabled = true;
  try {
    show(await request('PUT', '', fields()));
    status('Saved. New exports will use the active folder.');
  } catch (error) {
    status(error.name === 'TimeoutError' ? 'The save request timed out. Reload to check the active folder.' : error.message, true);
  } finally {
    el('save-button').disabled = false;
  }
});
load();
