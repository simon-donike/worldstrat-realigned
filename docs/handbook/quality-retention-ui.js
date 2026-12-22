'use strict';

(() => {
  const root = document.getElementById('quality-retention');
  const data = window.WORLDSTRAT_RETENTION || window.WORLDSTRAT_DATA?.retention;
  if (!root || !data || !data.splits) return;

  // The standalone handbook and the explorer use the same controls. Each
  // supplies its own counts so a local pilot displays its actual retention.
  root.innerHTML = `
    <div class="quality-retention-controls" role="group" aria-label="Quality subset controls">
      <label for="quality-mode">Selection
        <select id="quality-mode">
          <option value="minimum">Minimum score</option>
          <option value="band">Single band</option>
        </select>
      </label>
      <label for="quality-split">Split
        <select id="quality-split">
          <option value="all">All pairs</option>
          <option value="train">Train</option>
          <option value="val">Validation</option>
          <option value="test">Test</option>
          <option value="unknown">Unknown</option>
        </select>
      </label>
      <div class="quality-retention-presets" role="group" aria-label="Quality presets"></div>
      <label for="quality-cutoff" class="quality-slider"><span>Minimum score <output id="quality-cutoff-value" for="quality-cutoff">0.60</output></span>
        <input id="quality-cutoff" type="range" min="0" max="1" step="0.01" value="0.60" aria-describedby="quality-cutoff-help">
      </label>
    </div>
    <p id="quality-cutoff-help" class="quality-retention-help">Pairs at or above the minimum stay in this selection.</p>
    <div class="quality-retention-summary" aria-live="polite" aria-atomic="true">
      <div><strong id="quality-retained">—</strong><span>Retained</span></div>
      <div><strong id="quality-dropped">—</strong><span>Excluded</span></div>
      <div><strong id="quality-share">—</strong><span>Share kept</span></div>
    </div>
    <div class="quality-curves">
    <svg id="quality-retention-chart" class="quality-retention-chart" viewBox="0 0 720 300" role="img" aria-labelledby="quality-chart-title quality-chart-desc">
      <title id="quality-chart-title">Pairs retained and dropped by quality cutoff</title>
      <desc id="quality-chart-desc">The number of retained pairs decreases as the minimum quality score increases.</desc>
      <g class="quality-retention-grid" aria-hidden="true"></g>
      <g class="quality-retention-axis" aria-hidden="true"></g>
      <polyline class="quality-retention-retained" aria-hidden="true"></polyline>
      <polyline class="quality-retention-dropped" aria-hidden="true"></polyline>
      <line class="quality-retention-guide" aria-hidden="true"></line>
      <circle class="quality-retention-dot" aria-hidden="true" r="5"></circle>
    </svg>
    <div class="quality-retention-legend" aria-hidden="true"><span><i class="retained"></i>Retained</span><span><i class="dropped"></i>Excluded</span></div>
    </div>
    <div class="quality-bands" hidden></div>
    <p class="quality-query"><code id="quality-query"></code></p>
  `;
  root.hidden = false;
  const query = root.querySelector('#quality-query');
  const slider = root.querySelector('#quality-cutoff');
  const split = root.querySelector('#quality-split');
  const cutoffValue = root.querySelector('#quality-cutoff-value');
  const retained = root.querySelector('#quality-retained');
  const dropped = root.querySelector('#quality-dropped');
  const share = root.querySelector('#quality-share');
  const chart = root.querySelector('#quality-retention-chart');
  const retainedLine = chart.querySelector('.quality-retention-retained');
  const droppedLine = chart.querySelector('.quality-retention-dropped');
  const guide = chart.querySelector('.quality-retention-guide');
  const dot = chart.querySelector('.quality-retention-dot');
  const mode = root.querySelector('#quality-mode');
  const help = root.querySelector('#quality-cutoff-help');
  const curves = root.querySelector('.quality-curves');
  const bandPlot = root.querySelector('.quality-bands');
  const presets = root.querySelector('.quality-retention-presets');
  const bands = Object.entries(data.categories).sort((a, b) => a[1] - b[1]).map(([name, lower]) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'quality-retention-preset';
    button.dataset.qualityCategory = name;
    presets.append(button);
    const bar = document.createElement('div');
    bar.className = 'quality-band-row';
    bar.innerHTML = '<span></span><i></i><span></span>';
    bandPlot.append(bar);
    const title = name[0].toUpperCase() + name.slice(1);
    bar.firstChild.textContent = title;
    return {name, lower, title, button, bar, index: Math.round(lower * 100)};
  });
  const format = (n) => Number(n).toLocaleString('en');
  const series = () => data.splits[split.value] || data.splits.all;
  const coordinateX = (index, length) => 70 + (610 * index) / Math.max(1, length - 1);
  const coordinateY = (value, maximum) => 230 - (190 * value) / Math.max(1, maximum);
  const makeText = (text, x, y, anchor = 'middle') => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    node.textContent = text;
    node.setAttribute('x', x);
    node.setAttribute('y', y);
    node.setAttribute('text-anchor', anchor);
    return node;
  };

  function drawAxes(maximum) {
    const grid = chart.querySelector('.quality-retention-grid');
    const axis = chart.querySelector('.quality-retention-axis');
    grid.replaceChildren();
    axis.replaceChildren();
    for (let i = 0; i < 4; i += 1) {
      const y = 40 + (190 * i) / 3;
      const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      line.setAttribute('x1', 70);
      line.setAttribute('x2', 680);
      line.setAttribute('y1', y);
      line.setAttribute('y2', y);
      grid.append(line);
      axis.append(makeText(format(Math.round(maximum * (1 - i / 3))), 60, y + 4, 'end'));
    }
    for (const fraction of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
      const x = 70 + 610 * fraction;
      axis.append(makeText(fraction.toFixed(1), x, 260));
    }
    axis.append(makeText('Minimum quality score', 375, 289));
  }

  function drawCurves(counts, index) {
    const maximum = counts[0];
    const keptPoints = counts.map((value, i) => `${coordinateX(i, counts.length)},${coordinateY(value, maximum)}`).join(' ');
    const droppedPoints = counts.map((value, i) => `${coordinateX(i, counts.length)},${coordinateY(maximum - value, maximum)}`).join(' ');
    retainedLine.setAttribute('points', keptPoints);
    droppedLine.setAttribute('points', droppedPoints);
    const x = coordinateX(index, counts.length);
    const y = coordinateY(counts[index], maximum);
    guide.setAttribute('x1', x);
    guide.setAttribute('x2', x);
    guide.setAttribute('y1', 40);
    guide.setAttribute('y2', 230);
    dot.setAttribute('cx', x);
    dot.setAttribute('cy', y);
    drawAxes(maximum);
  }

  function draw() {
    const counts = series();
    const maximum = counts[0];
    const label = split.value === 'all' ? 'pairs' : split.options[split.selectedIndex].text.toLowerCase() + ' pairs';
    const index = Math.round(Number(slider.value) * 100);
    const threshold = (index / 100).toFixed(2);
    const single = mode.value === 'band';
    const current = bands.filter(band => band.index <= index).at(-1);
    slider.closest('label').hidden = single;
    curves.hidden = single;
    bandPlot.hidden = !single;
    let keep = counts[index];
    bands.forEach(({button, bar, title, lower, index: start}, i) => {
      const next = bands[i + 1];
      // Subtraction keeps the lower bound inclusive and the upper bound exclusive.
      const size = counts[start] - (next ? counts[next.index] : 0);
      const active = single ? current.index === start : index === start;
      button.setAttribute('aria-pressed', active);
      if (single) {
        button.textContent = title;
        bar.classList.toggle('is-selected', active);
        bar.querySelector('i').style.setProperty('--share', (maximum ? 100 * size / maximum : 0) + '%');
        bar.lastChild.textContent = format(size);
        if (active) {
          keep = size;
          const range = next ? lower.toFixed(2) + ' ≤ score < ' + next.lower.toFixed(2) : lower.toFixed(2) + ' ≤ score ≤ 1.00';
          help.textContent = title + ' only · ' + range;
        }
      } else if (!button.querySelector('span')) {
        button.innerHTML = '<i> · </i><span></span>';
        button.prepend(lower === 0 ? 'All' : title);
        button.querySelector('span').textContent = lower.toFixed(2);
      }
    });
    const drop = maximum - keep;
    if (!single) {
      drawCurves(counts, index);
      help.textContent = `The cutoff applies to ${format(maximum)} ${label}. All files stay available.`;
      cutoffValue.textContent = threshold;
      slider.setAttribute('aria-valuetext', threshold);
      chart.querySelector('desc').textContent = `${format(keep)} of ${format(maximum)} ${label} are retained at a minimum score of ${threshold}. ${format(drop)} are excluded by this filter.`;
    }
    const selection = split.value === 'all' ? '' : `split="${split.value}", `;
    const filter = single ? `quality_category="${current.name}"` : `min_quality=${threshold}`;
    query.textContent = `WorldStratRealigned(root, ${selection}${filter})`;
    retained.textContent = format(keep);
    dropped.textContent = format(drop);
    share.textContent = maximum ? ((100 * keep) / maximum).toFixed(1) + '%' : '—';
  }

  slider.value = data.defaultMin.toFixed(2);
  slider.addEventListener('input', draw);
  split.addEventListener('change', draw);
  mode.addEventListener('change', draw);
  for (const {button, lower} of bands) {
    button.addEventListener('click', () => {
      slider.value = lower.toFixed(2);
      draw();
    });
  }
  draw();
})();
