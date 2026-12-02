/* Shared result fields and vehicle overlays for the upload and live views. */
(() => {
  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function fields(items) {
    const list = element('dl', undefined, 'result-fields');
    for (const [label, value, className] of items) {
      const item = element('div', undefined, className);
      item.append(element('dt', label), element('dd', value));
      list.append(item);
    }
    return list;
  }

  function plateFields(ocr, onSplit) {
    const parts = ocr?.plate_parts;
    const full = parts?.full_text || ocr?.text || '';
    const choose = /^[0-9]{5,6}$/.test(full) &&
      (!parts?.plate_code || parts.split_basis === 'visual_ctc_gap');
    const result = element('div');
    const plate = fields([
      ['Full plate reading', full || 'Unreadable', 'full-plate'],
      ['Registration code', parts?.plate_code ?? '—', 'plate-part'],
      ['Plate number', parts?.plate_number ?? '—', 'plate-part'],
    ]);
    result.append(plate);
    if (parts?.split_basis === 'reviewed_explicit_separator') {
      result.append(element('p', 'Split confirmed from the image.', 'plate-split-note'));
    } else if (choose) {
      const note = element('p', parts?.plate_code ? 'Suggested split. Confirm it from the image.' :
        'Choose the split shown on the plate.', 'plate-split-note');
      note.setAttribute('aria-live', 'polite');
      const choices = element('div', undefined, 'plate-split-choices');
      choices.style.cssText = 'display:flex;flex-wrap:wrap;gap:8px';
      const buttons = [1, 2].map(cut => {
        const code = full.slice(0, cut);
        const number = full.slice(cut);
        const button = element('button', `${code} + ${number}`);
        button.type = 'button';
        button.className = 'secondary';
        button.setAttribute('aria-pressed', 'false');
        button.addEventListener('click', () => {
          const values = plate.querySelectorAll('dd');
          values[1].textContent = code;
          values[2].textContent = number;
          buttons.forEach(option => option.setAttribute('aria-pressed', String(option === button)));
          note.textContent = onSplit?.(code, number) || 'Split selected for this preview.';
        });
        return button;
      });
      choices.append(...buttons);
      result.append(note, choices);
    }
    return result;
  }

  function vehicleSection(result) {
    if (!result?.vehicle_status || result.vehicle_status === 'disabled') return null;
    const section = element('section', undefined, 'vehicle-results');
    section.append(element('h3', 'Vehicle details'));
    const vehicles = result.vehicles ?? [];
    if (!vehicles.length) {
      const detail = {
        unavailable: 'Vehicle analysis is unavailable.',
        unassociated: 'No vehicle could be safely linked to the plate.',
      }[result.vehicle_status] || 'No vehicle detected.';
      section.append(element('p', detail, 'vehicle-note'));
      return section;
    }

    vehicles.forEach(vehicle => {
      const card = element('div', undefined, 'vehicle-card');
      const plateRefs = (vehicle.plate_indices ?? []).map(i => i + 1);
      const association = plateRefs.length
        ? `Linked to plate ${plateRefs.join(', ')}`
        : 'Visible vehicle · no mapped plate';
      card.append(element('p', association, 'vehicle-note'));
      const type = vehicle.type_ambiguous ? 'Uncertain' : (vehicle.vehicle_type || 'Unknown');
      card.append(fields([['Vehicle type', type, 'vehicle-type']]));
      if (vehicle.type_ambiguous) {
        card.append(element('p', 'The detector returned competing types for this vehicle. Check the image.',
                            'vehicle-note'));
      } else if (vehicle.detection_pass === 'recovery') {
        card.append(element('p', 'Vehicle linked on a second detection pass. Check the image.',
                            'vehicle-note'));
      }
      section.append(card);
    });
    return section;
  }

  function drawVehicles(ctx, vehicles, scale) {
    ctx.save();
    ctx.strokeStyle = '#ffca75';
    ctx.fillStyle = '#ffca75';
    ctx.lineWidth = 2 * scale;
    ctx.setLineDash([6 * scale, 4 * scale]);
    ctx.font = `bold ${12 * scale}px Segoe UI`;
    ctx.textBaseline = 'top';
    for (const vehicle of vehicles ?? []) {
      const [x1, y1, x2, y2] = vehicle.box;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.fillText('Vehicle', x1 + 3 * scale, y1 + 3 * scale);
    }
    ctx.restore();
  }

  function exportSummary(result) {
    const saved = result?.export;
    if (!saved) return null;
    const destination = saved.folder ? `Saved in ${saved.folder}` : 'Saved together';
    return element('p', `${destination}: ${[saved.image_filename, saved.xml_filename].filter(Boolean).join(' and ')}`,
                   'export-note');
  }

  window.anprResults = { plateFields, vehicleSection, drawVehicles, exportSummary };
})();
