const element = id => document.getElementById(id);
const text = (id, value) => { element(id).textContent = value; };
const endpoint = '/ops/ocr-learning';
let displayedCandidate;
let busy = false;

async function request(path = '', method = 'GET') {
  const key = element('model-key').value.trim();
  const response = await fetch(endpoint + path, {method, cache: 'no-store', signal: AbortSignal.timeout(15000),
    headers: {'X-ANPR-Local-Settings': '1', ...(key && {'X-Site-Admin-Key': key})}});
  const value = await response.json();
  if (!response.ok) throw Object.assign(new Error(value.detail || 'The request failed.'), {status: response.status});
  return value;
}

function render({active, enabled, candidate, progress, minimum_train, minimum_benchmark, min_improvement}) {
  element('model-unlock').hidden = true;
  element('training-panel').hidden = false;
  text('active-model', `Active OCR: ${active || 'Unavailable'}`);
  const train = progress.training ?? 0;
  const benchmark = progress.benchmark ?? 0;
  text('training-counts', `${train} verified training identities (minimum ${minimum_train}) · ${benchmark} held-out identities (minimum ${minimum_benchmark})`);
  text('training-detail', enabled ? progress.message || 'Waiting for the first review scan.' : 'Automatic training is disabled.');
  displayedCandidate = candidate?.id;
  element('candidate-panel').hidden = !candidate;
  element('model-actions').hidden = candidate?.status !== 'eligible';
  if (!candidate) return;

  const labels = {training: 'Training and evaluating the candidate.', eligible: 'Passed the quality checks. Awaiting your decision.',
    failed_gate: 'Quality checks failed. The active OCR continues serving.', approved: 'Approved and active.',
    rejected: 'Rejected. The previous OCR continues serving.', error: 'Training failed. See the local training log.', interrupted: 'Training was interrupted.'};
  text('candidate-state', labels[candidate.status] || candidate.status);
  text('candidate-id', `${candidate.baseline_id} → ${candidate.id.slice(0, 12)} · ${new Date(candidate.started).toLocaleString()}`);
  const {report} = candidate;
  element('model-table').hidden = !report.baseline;
  text('comparison-detail', '');
  if (report.baseline) {
    for (const name of ['baseline', 'candidate']) {
      const score = report[name];
      text(`${name}-exact`, `${score.exact}/${score.total}`);
      text(`${name}-cer`, `${(100 * score.cer).toFixed(2)}%`);
    }
    text('comparison-detail', `${report.corrected} corrected · ${report.regressed} previously correct readings lost · ${report.fresh_corrected}/${report.fresh_total} newly held-out plates corrected. Approval requires at least ${min_improvement} fixes, zero lost exact reads, lower character error and at least one fix on newly held-out plates.`);
  }
}

async function refresh() {
  if (busy) return;
  try {
    render(await request());
    text('model-status', '');
  } catch (error) {
    element('model-unlock').hidden = error.status !== 401;
    text('model-status', error.status === 401 ? 'Use localhost or enter the site administrator key.' : error.message);
  }
}

async function decide(choice) {
  if (!displayedCandidate || busy) return;
  busy = true;
  for (const id of ['approve-model', 'reject-model']) element(id).disabled = true;
  try {
    render(await request(`/${encodeURIComponent(displayedCandidate)}/${choice}`, 'POST'));
    text('model-status', choice === 'approve' ? 'Approved. New recognition requests will use the approved OCR.' : 'Candidate rejected.');
  } catch (error) {
    text('model-status', error.message);
  } finally {
    busy = false;
    for (const id of ['approve-model', 'reject-model']) element(id).disabled = false;
  }
}

element('model-unlock').onsubmit = event => { event.preventDefault(); refresh(); };
element('approve-model').onclick = () => decide('approve');
element('reject-model').onclick = () => decide('reject');
refresh();
setInterval(refresh, 15000);
