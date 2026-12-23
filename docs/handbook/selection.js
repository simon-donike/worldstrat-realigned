(function () {
  'use strict';

  const root = document.querySelector('.hs-selection');
  const rows = window.HANDBOOK_SELECTION;
  if (!root || !Array.isArray(rows) || rows.length === 0) return;

  const svg = root.querySelector('.hs-chart');
  const note = root.querySelector('.hs-chart-note');
  const tbody = root.querySelector('.hs-candidate-table tbody');
  const svgNamespace = 'http://www.w3.org/2000/svg';
  const metrics = {
    quality_score: {
      label: 'quality score',
      max: 1,
      format: (value) => value.toFixed(2),
    },
    clear_fraction: {
      label: 'clear fraction',
      max: 1,
      format: (value) => value.toFixed(2),
    },
    sam_deg: {
      label: 'SAM (degrees)',
      max: Math.max(...rows.map((row) => row.sam_deg || 0)) * 1.12,
      format: (value) => (value == null ? '—' : value.toFixed(1)),
    },
  };

  function svgElement(tag, attributes = {}) {
    const element = document.createElementNS(svgNamespace, tag);
    for (const [name, value] of Object.entries(attributes)) {
      element.setAttribute(name, value);
    }
    return element;
  }

  function addText(x, y, text, attributes = {}) {
    const element = svgElement('text', { x, y, ...attributes });
    element.textContent = text;
    svg.append(element);
  }

  function drawChart(metricName) {
    const metric = metrics[metricName];
    const width = Math.max(340, Math.round(svg.clientWidth));
    const height = width < 450 ? 210 : 270;
    const left = 46;
    const right = 18;
    const top = 24;
    const bottom = 42;
    const innerWidth = width - left - right;
    const innerHeight = height - top - bottom;

    svg.replaceChildren();
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('aria-label', `Visit number versus ${metric.label}`);

    for (const fraction of [0, 0.25, 0.5, 0.75, 1]) {
      const y = top + innerHeight * (1 - fraction);
      svg.append(
        svgElement('line', {
          x1: left,
          y1: y,
          x2: width - right,
          y2: y,
          stroke: 'var(--line)',
          'stroke-width': 1,
        }),
      );
      addText(left - 8, y + 4, metric.format(metric.max * fraction), {
        'text-anchor': 'end',
        fill: 'var(--muted)',
        'font-size': 11,
      });
    }

    rows.forEach((row, index) => {
      const x = left + (innerWidth * index) / (rows.length - 1);
      const value = row[metricName];
      const baseline = top + innerHeight;
      if (value == null) {
        addText(x, baseline - 5, '—', { 'text-anchor': 'middle', fill: 'var(--muted)' });
      } else {
        const y = baseline - (innerHeight * value) / metric.max;
        const color = row.selected ? 'var(--orange)' : row.quality_category === 'tight' ? '#2d875d' : row.quality_category === 'balanced' ? '#b57622' : '#8a6f45';
        const point = svgElement('circle', {
          cx: x,
          cy: y,
          r: row.selected ? 6 : 4,
          fill: row.selected ? color : 'var(--surface)',
          stroke: color,
          'stroke-width': row.selected ? 3 : 2,
        });
        const title = svgElement('title');
        title.textContent = 'Visit ' + row.n + ' · ' + metric.label + ' ' + value.toFixed(3);
        point.append(title);
        svg.append(
          svgElement('line', {
            x1: x,
            y1: baseline,
            x2: x,
            y2: y,
            stroke: color,
            'stroke-width': row.selected ? 3 : 2,
          }),
          point,
        );
      }
      addText(x, height - 19, row.n, {
        'text-anchor': 'middle',
        fill: 'var(--muted)',
        'font-size': 11,
      });
    });

    addText(left, 14, metric.label, { fill: 'var(--muted)', 'font-size': 12 });
    const selected = rows.find((row) => row.selected);
    note.textContent = `Visit ${selected.n} is selected. Its ${metric.label} is ${metric.format(selected[metricName])}. It ranks ${selected.selection_rank} of 16.`;
    if (metricName === 'sam_deg') note.textContent += ' Dashes mark missing angles.';
  }

  function addCell(row, value, className = '') {
    const cell = document.createElement('td');
    if (className) cell.className = className;
    cell.textContent = value;
    row.append(cell);
  }

  function renderTable() {
    tbody.replaceChildren();
    for (const candidate of rows) {
      const row = document.createElement('tr');
      if (candidate.selected) row.className = 'is-selected';
      const status = candidate.quality_category + (candidate.selected ? ' ✓' : '');
      addCell(row, candidate.n, 'hs-visit');
      addCell(row, status, candidate.quality_category !== 'review' ? 'hs-pass' : 'hs-fail');
      addCell(row, candidate.quality_score.toFixed(3));
      addCell(row, candidate.selection_rank);
      addCell(row, Math.abs(candidate.delta_days));
      addCell(row, `${(candidate.clear_fraction * 100).toFixed(1)}%`);
      addCell(row, candidate.sam_deg == null ? '—' : `${candidate.sam_deg.toFixed(2)}°`);
      addCell(row, candidate.mae == null ? "—" : candidate.mae.toFixed(4));
      addCell(row, candidate.flags.length ? candidate.flags.join(', ') : '—');
      tbody.append(row);
    }
  }

  root.querySelectorAll('.hs-metric').forEach((button) => {
    button.setAttribute('aria-pressed', button.classList.contains('is-active'));
    button.addEventListener('click', () => {
      root.querySelectorAll('.hs-metric').forEach((item) => {
        item.classList.remove('is-active');
        item.setAttribute('aria-pressed', item === button);
      });
      button.classList.add('is-active');
      drawChart(button.dataset.metric);
    });
  });

  new ResizeObserver(() => drawChart(root.querySelector('.hs-metric.is-active').dataset.metric)).observe(
    svg.parentElement,
  );
  renderTable();
  drawChart('quality_score');
})();
