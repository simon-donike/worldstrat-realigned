(() => {
  const root = document.getElementById('outcomes');
  if (!root || !window.HANDBOOK_OUTCOMES) return;
  const data = window.HANDBOOK_OUTCOMES;
  const metric = root.querySelector('#oh-metric');
  const split = root.querySelector('#oh-split');
  const chart = root.querySelector('#oh-chart');
  const bars = root.querySelector('.oh-bars');
  const grid = root.querySelector('.oh-grid');
  const axis = root.querySelector('.oh-axis');
  const before = root.querySelector('#oh-before');
  const after = root.querySelector('#oh-after');
  const count = root.querySelector('#oh-count');
  const caption = root.querySelector('#oh-caption');
  const NS = 'http://www.w3.org/2000/svg';
  const make = (name, attrs = {}) => {
    const el = document.createElementNS(NS, name);
    Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, value));
    return el;
  };
  const fmt = (v, digits) => Number(v).toFixed(digits);
  function draw() {
    const m = data.metrics[metric.value];
    const g = m.groups[split.value];
    const edges = m.edges;
    const outerWidth = Math.max(335, Math.min(780, chart.clientWidth));
    const width = outerWidth - 80;
    const height = outerWidth < 550 ? 240 : 300;
    chart.setAttribute('viewBox', '0 0 ' + outerWidth + ' ' + height);
    const left = 60;
    const top = 44;
    const bottom = 57;
    const plotHeight = height - top - bottom;
    const max = Math.max(...g.before, ...g.after, 1);
    bars.replaceChildren();
    grid.replaceChildren();
    axis.replaceChildren();
    for (let i = 0; i < 4; i += 1) {
      const y = top + (plotHeight * i) / 3;
      grid.append(make('line', { x1: left, y1: y, x2: left + width, y2: y }));
      const label = make('text', { x: left - 8, y: y + 4, 'text-anchor': 'end' });
      label.textContent = Math.round(max * (1 - i / 3));
      axis.append(label);
    }
    const bw = width / g.before.length;
    g.before.forEach((value, index) => {
      const barHeight = (value / max) * plotHeight;
      bars.append(
        make('rect', {
          class: 'before',
          x: left + index * bw + 1,
          y: top + plotHeight - barHeight,
          width: bw * 0.45,
          height: barHeight,
        }),
      );
    });
    g.after.forEach((value, index) => {
      const barHeight = (value / max) * plotHeight;
      bars.append(
        make('rect', {
          class: 'after',
          x: left + index * bw + bw * 0.48,
          y: top + plotHeight - barHeight,
          width: bw * 0.45,
          height: barHeight,
        }),
      );
    });
    [0, 0.5, 1].forEach((fraction) => {
      const x = left + width * fraction;
      const label = make('text', {
        x,
        y: height - 31,
        'text-anchor': fraction === 0 ? 'start' : fraction === 1 ? 'end' : 'middle',
      });
      label.textContent = fmt(edges[0] + (edges[edges.length - 1] - edges[0]) * fraction, m.digits);
      axis.append(label);
    });
    const xLabel = make('text', {
      class: 'oh-axis-label',
      x: left + width / 2,
      y: height - 8,
      'text-anchor': 'middle',
    });
    xLabel.textContent = `${m.label} (${m.unit})`;
    axis.append(xLabel);
    const yLabel = make('text', {
      class: 'oh-axis-label',
      x: 14,
      y: top + plotHeight / 2,
      transform: `rotate(-90 14 ${top + plotHeight / 2})`,
      'text-anchor': 'middle',
    });
    yLabel.textContent = 'Scenes';
    axis.append(yLabel);
    const beforeLegend = make('rect', {
      class: 'oh-legend-before',
      x: left,
      y: 15,
      width: 12,
      height: 12,
      rx: 2,
    });
    axis.append(beforeLegend);
    const beforeText = make('text', { class: 'oh-legend-text', x: left + 18, y: 25 });
    beforeText.textContent = 'Before';
    axis.append(beforeText);
    const afterLegend = make('rect', {
      class: 'oh-legend-after',
      x: left + 90,
      y: 15,
      width: 12,
      height: 12,
      rx: 2,
    });
    axis.append(afterLegend);
    const afterText = make('text', { class: 'oh-legend-text', x: left + 108, y: 25 });
    afterText.textContent = 'After';
    axis.append(afterText);
    before.textContent = `${fmt(g.median_before, m.digits)} ${m.unit}`;
    after.textContent = `${fmt(g.median_after, m.digits)} ${m.unit}`;
    count.textContent = g.count.toLocaleString();
    caption.textContent =
      `${m.label} · ${split.options[split.selectedIndex].text}. ` +
      `${g.count.toLocaleString()} scenes have both measurements. ` +
      `${g.outside_before.toLocaleString()} before and ${g.outside_after.toLocaleString()} after values exceed the plotted pooled 98th-percentile range of ${fmt(g.range_max, m.digits)} ${m.unit}.`;
    chart.querySelector('desc').textContent =
      `${m.label} distribution for ${split.options[split.selectedIndex].text}. Before median ${fmt(g.median_before, m.digits)}, after median ${fmt(g.median_after, m.digits)} ${m.unit}. ${g.outside_before} before and ${g.outside_after} after values are outside the plotted range.`;
  }
  metric.addEventListener('change', draw);
  split.addEventListener('change', draw);
  new ResizeObserver(draw).observe(chart);
  draw();
})();
