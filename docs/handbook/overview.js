(() => {
  const view = document.querySelector('.viewer');
  const panes = view.querySelector('.panes');
  const scene = view.querySelector('#scene');
  const modes = view.querySelectorAll('[data-mode]');
  const minus = view.querySelector('#minus');
  const plus = view.querySelector('#plus');
  let mode = 'rgb',
    scale = 1,
    x = 0,
    y = 0,
    drag;

  function position() {
    // Translation is a fraction of a single pane, shared across both grids.
    const limit = (scale - 1) / 2;
    x = Math.max(-limit, Math.min(limit, x));
    y = Math.max(-limit, Math.min(limit, y));
    panes.style.setProperty('--shift', 'translate(' + 100 * x + '%, ' + 100 * y + '%) scale(' + scale + ')');
    panes.classList.toggle('magnified', scale > 1);
    view.querySelector('#scale').textContent = scale + '×';
    minus.disabled = scale === 1;
    plus.disabled = scale === 4;
  }
  function zoom(factor) {
    scale *= factor;
    x *= factor;
    y *= factor;
    position();
  }
  function show() {
    const option = scene.selectedOptions[0];
    const base = 'assets/overview-' + scene.value + '-' + mode + '-';
    const images = view.querySelectorAll('img');
    images[0].src = base + 'lr.webp';
    images[1].src = base + 'hr.webp';
    const description =
      option.text + (mode === 'rgb' ? ' in natural color' : ' in near infrared, red and green');
    images[0].alt = 'Sentinel-2 input. ' + description;
    images[1].alt = 'Registered SPOT target. ' + description;
    document.querySelector('#identifier').textContent = 'Landcover-' + scene.value;
    document.querySelector('#dates').textContent =
      'Sentinel-2 on ' + option.dataset.lr + ' · SPOT on ' + option.dataset.hr;
    document.querySelector('#observation').textContent =
      mode === 'rgb'
        ? option.dataset.note
        : 'Near infrared appears in red. Compare the vegetation boundaries on the two grids.';
    modes.forEach((button) => button.setAttribute('aria-pressed', button.dataset.mode === mode));
    position();
  }
  plus.onclick = () => zoom(2);
  minus.onclick = () => zoom(0.5);
  modes.forEach(
    (button) =>
      (button.onclick = () => {
        mode = button.dataset.mode;
        show();
      }),
  );
  scene.onchange = () => {
    scale = 1;
    show();
  };
  panes.onpointerdown = (event) => {
    if (scale === 1 || !event.isPrimary) return;
    drag = { x, y, startX: event.clientX, startY: event.clientY };
    panes.setPointerCapture(event.pointerId);
  };
  panes.onpointermove = (event) => {
    if (!drag || !event.isPrimary) return;
    x = drag.x + (event.clientX - drag.startX) / view.querySelector('#input-image').clientWidth;
    y = drag.y + (event.clientY - drag.startY) / view.querySelector('#input-image').clientHeight;
    position();
  };
  panes.onlostpointercapture = () => {
    drag = null;
  };
  panes.onkeydown = (event) => {
    if (scale === 1) return;
    const offsets = { ArrowLeft: [0.1, 0], ArrowRight: [-0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] };
    if (!offsets[event.key]) return;
    event.preventDefault();
    x += offsets[event.key][0];
    y += offsets[event.key][1];
    position();
  };
  view.querySelector('.tools').hidden = false;
  show();
})();
