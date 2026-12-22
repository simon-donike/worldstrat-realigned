(() => {
  'use strict';

  document.querySelectorAll('[data-lab-metric-card] .lab-bar-track i').forEach((bar) => {
    const value = Number(bar.dataset.value || 0);
    const max = Number(bar.dataset.max || 1);
    bar.style.width = `${Math.max(3, Math.min(100, (100 * value) / max))}%`;
  });

  const panel = document.querySelector('[data-lab-errors]');
  if (!panel) return;
  const metrics = {
    sam: { label: 'SAM', unit: '°', before: 3.598682, after: 1.341442, max: 4 },
    mae: { label: 'MAE', unit: 'reflectance', before: 0.036917, after: 0.005232, max: 0.04 },
    rmse: { label: 'RMSE', unit: 'reflectance', before: 0.052693, after: 0.00799, max: 0.06 },
  };
  const bars = panel.querySelector('.lab-error-bars');
  const buttons = panel.querySelectorAll('[data-metric]');
  function draw(name) {
    const metric = metrics[name] || metrics.sam;
    bars.innerHTML = '';
    [
      ['Before correction', metric.before, 'before'],
      ['After correction', metric.after, 'after'],
    ].forEach(([label, value, kind]) => {
      const row = document.createElement('div');
      row.className = 'lab-error-row';
      const nameNode = document.createElement('span');
      nameNode.textContent = label;
      const track = document.createElement('div');
      track.className = 'lab-error-track';
      const fill = document.createElement('i');
      fill.className = kind;
      fill.style.width = `${Math.max(4, (100 * value) / metric.max)}%`;
      track.append(fill);
      const valueNode = document.createElement('b');
      valueNode.textContent = `${value < 0.1 ? value.toFixed(5) : value.toFixed(3)} ${metric.unit}`;
      row.append(nameNode, track, valueNode);
      bars.append(row);
    });
  }
  buttons.forEach((button) => button.setAttribute('aria-pressed', button.classList.contains('is-active')));
  buttons.forEach((button) =>
    button.addEventListener('click', () => {
      buttons.forEach((item) => {
        item.classList.toggle('is-active', item === button);
        item.setAttribute('aria-pressed', item === button);
      });
      draw(button.dataset.metric);
    }),
  );
  draw('sam');
})();
