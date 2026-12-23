'use strict';

const $ = id => document.getElementById(id);
const modes = {
  input: ['lr', 'after', 'native', 'Sentinel-2 · 10 m', 'Aligned SPOT · 1.5 m', 'Native SPOT · 1.5 m', 'Drag the aligned SPOT strip across the scene.'],
  registration: ['initial', 'registered', 'Native SPOT', 'Aligned SPOT', 'Orange lines mark Sentinel-2 edges. Drag the divider to see which roads and roofs move into place.'],
  radiometry: ['before', 'after', 'Aligned SPOT · Before color matching', 'Aligned SPOT · After color matching', 'Both images are aligned. Drag the divider to see how calibration changes the colors.']
};
const label = scene => scene.title || scene.label || scene.id;
const fmt = (v, unit='', digits=2) => Number.isFinite(v) ? v.toFixed(digits) + unit : '—';
const coord = (v, pos, neg) => Math.abs(v).toFixed(3) + '°' + (v<0 ? neg : pos);
const text = (tag, value) => {
  const node = document.createElement(tag);
  node.textContent = value;
  return node;
};

function renderQuality(data) {
  const stats = data.retention;
  if (data.version) $('release-version').textContent = '· v' + data.version;
  if (data.stage === 'pilot' || !stats) {
    $('curve-download').textContent = 'Full release ↓ CSV';
    $('curve-figure').textContent = 'Full release curves ↗';
  }
  if (!stats || !data.qualityCategories) {
    $('quality-overview').textContent = 'This dataset predates the three quality bands. The handbook describes the current release.';
    $('band-counts').hidden = true;
    document.querySelectorAll('.quality-copy > p:not(.lead,.eyebrow)').forEach(p => { p.hidden = true; });
    return;
  }
  const {all, train} = stats.splits;
  const format = value => value.toLocaleString('en');
  const atDefault = Math.round(stats.defaultMin * 100);
  $('quality-overview').textContent = 'All ' + format(all[0]) + ' pairs stay available. The default score cutoff of ' +
    stats.defaultMin.toFixed(2) + ' includes Balanced and Tight. That gives you ' + format(all[atDefault]) +
    ' pairs across all splits, including ' + format(train[atDefault]) + ' training pairs.';
  const bands = Object.entries(stats.categories).sort((a, b) => a[1] - b[1]);
  bands.forEach(([label, lower], index) => {
    const upper = bands[index + 1]?.[1];
    const withinBand = train[Math.round(lower * 100)] - (upper == null ? 0 : train[Math.round(upper * 100)]);
    $('total-' + label).textContent = format(data.qualityCategories[label]);
    $('train-' + label).textContent = format(withinBand);
  });
}

function renderBandMetrics(id, bands, caption) {
  const details = $(id);
  details.hidden = !bands;
  if (!bands) return;
  if (!details.querySelector('table')) {
    details.append($('band-table').content.cloneNode(true));
  }
  details.querySelector('caption').textContent = caption;
  const names = {B04: 'Red', B03: 'Green', B02: 'Blue', B08: 'NIR'};
  details.querySelector('tbody').replaceChildren(...Object.entries(names).map(([code, name]) => {
    const band = bands[code];
    const row = document.createElement('tr');
    const heading = text('th', name);
    heading.scope = 'row';
    heading.append(' ', text('span', code));
    row.append(heading, text('td', fmt(band?.mae, '', 5)), text('td', fmt(band?.rmse, '', 5)),
      text('td', fmt(band?.bias, '', 5)), text('td', fmt(band?.correlation, '', 3)));
    return row;
  }));
}

function renderResults(data) {
  const highlights = $('selection-note');
  if (data.curated) {
    highlights.textContent = 'Selected examples · ' + data.scenes.length + ' training pairs · Same day or one day apart';
    highlights.hidden = false;
  }
  const total = data.count.toLocaleString('en');
  renderBandMetrics('release-bands', data.medianPerBand, 'Proxy medians across ' + total + ' scenes');
  $('stage').textContent = (data.stage === 'pilot' ? 'Pilot' : 'Full release') +
    (data.version ? ' · v' + data.version : '') + ' · Native SPOT and aligned SPOT';
  $('coverage').textContent = 'We compared ' + data.candidates.toLocaleString('en') +
    ' Sentinel-2 visits and selected one for each of ' + total + ' SPOT scenes. These medians cover all quality bands. ' +
    'We could measure local shifts in ' + data.measured.toLocaleString('en') + ' scenes.';
  const metrics = [
    ['Residual shift', 'Sentinel-2 pixels · lower is better', data.medianResidualBefore, data.medianResidualAfter, ''],
    ['Image correlation', 'Normalized · higher is better', data.medianNccBefore, data.medianNccAfter, ''],
    ['Proxy spectral angle', 'Degrees · lower is better', data.medianSamBefore, data.medianSamAfter, '°']
  ];
  for (const [title, hint, a, b, unit] of metrics) {
    const item = document.createElement('article');
    item.className = 'metric';
    const direction = text('p', hint);
    direction.className = 'direction';
    const value = document.createElement('div');
    value.className = 'value';
    value.append(text('span', fmt(a,unit,3) + ' → '), text('strong', fmt(b,unit,3)));
    item.append(text('h3', title), direction, value);
    $('metrics').append(item);
  }
  if ([data.medianAreaMaeBefore, data.medianAreaMaeAfter].every(Number.isFinite)) {
    $('pixels').textContent = 'Averaging SPOT onto the 10 m grid, the median four-band mean absolute error (MAE) fell from ' +
      data.medianAreaMaeBefore.toFixed(5) + ' to ' + data.medianAreaMaeAfter.toFixed(5) +
      ' in reflectance units. This check uses the stored pixels, including calibration areas. The quality score uses the separate proxy MAE.';
  }
}

const coverMap = $('cover-map');
const layer = $('cover-layer');
const showCover = $('show-cover');
const opacity = $('cover-opacity');

function updateCover() {
  opacity.disabled = !showCover.checked;
  layer.hidden = !showCover.checked || coverMap.hidden || !coverMap.naturalWidth;
  layer.style.opacity = opacity.valueAsNumber / 100;
}
showCover.onchange = opacity.oninput = updateCover;
coverMap.onload = () => {
  // Gallery previews stretch the full Sentinel-2 grid onto a square SPOT frame
  // before the viewer applies its responsive crop and zoom.
  const context = layer.getContext('2d');
  context.clearRect(0, 0, layer.width, layer.height);
  context.imageSmoothingEnabled = false;
  context.drawImage(coverMap, 0, 0, layer.width, layer.height);
  updateCover();
};
coverMap.onerror = () => {
  layer.hidden = $('cover-controls').hidden = true;
};

function renderManifest(s) {
  layer.hidden = true;
  $('cover-controls').hidden = coverMap.hidden = !s.cover?.map;
  const panel = $('scene-card');
  panel.hidden = !s.cover && !Number.isFinite(s.qualityScore);
  if (panel.hidden) return;
  $('record-id').textContent = s.id;
  $('record-info').textContent = [
    s.split && s.split + ' split',
    s.visit && 'Visit ' + s.visit + ' of 16',
    Number.isFinite(s.dayGap) && (s.dayGap === 0 ? 'Same day' :
      Math.abs(s.dayGap) + (Math.abs(s.dayGap) === 1 ? ' day apart' : ' days apart'))
  ].filter(Boolean).join(' · ');
  const category = s.qualityCategory;
  $('record-score').textContent = fmt(s.qualityScore, '', 3) + (category ? ' · ' + category[0].toUpperCase() + category.slice(1) : '');
  $('record-clear').textContent = Number.isFinite(s.clear) ? fmt(100 * s.clear, '%', 1) : '—';
  $('record-residual').textContent = fmt(s.medianShiftHR, ' HR px', 3);
  $('record-local').textContent = fmt(s.localShiftLR, ' LR px', 3);
  $('record-mae').textContent = fmt(s.proxyMae, '', 5);
  $('record-angle').textContent = fmt(s.samAfter, '°');
  renderBandMetrics('scene-bands', s.perBand, label(s) + ' · Proxy metrics');
  $('cover-panel').hidden = !s.cover;
  if (!s.cover) return;
  if (s.cover.map) {
    coverMap.src = s.path + '-cover.png?v=1.1.0c';
    coverMap.alt = 'WorldCover on the Sentinel-2 grid for ' + s.id;
  }
  $('cover-legend').replaceChildren(...s.cover.classes.map(([code, name, share, color]) => {
    const row = document.createElement('div');
    const swatch = document.createElement('i');
    swatch.style.backgroundColor = color;
    row.title = 'Class ' + code;
    row.append(swatch, text('span', name), text('b', share < 0.1 ? '<0.1%' : fmt(share, '%', 1)));
    return row;
  }));
  $('cover-valid').textContent = s.cover.valid
    ? fmt(100 * s.cover.valid, '%', 1) + ' mapped · Shares of mapped pixels'
    : 'No mapped pixels';
}

function explorer(scenes) {
  const requested = new URLSearchParams(location.search).get('scene');
  let index = Math.max(0, scenes.findIndex(s => s.id === requested));
  let mode = 'input', generation = 0, shownScene, shownMode;
  const tabs = Array.from(document.querySelectorAll('[data-mode]'));
  const viewer = $('viewer');
  const slider = $('compare-slider');
  const halfStrip = Number(slider.min);
  const bandButtons = Array.from(document.querySelectorAll('[data-band]'));
  let nir = false;
  const imagePath = (s, view, infrared) =>
    s.path + '-' + view + (infrared && s.hasNir ? '-nir' : '') + '.webp?v=1.1.0c';

  bandButtons.forEach(button => button.onclick = () => {
    nir = button.dataset.band === 'nir';
    render();
  });
  const positions = {input: 50, registration: 50, radiometry: 50};
  function fitLabels() {
    const middle = $('middle').getBoundingClientRect();
    const left = $('left'), right = $('right');
    left.style.visibility = middle.width && left.getBoundingClientRect().right + 5 > middle.left ? 'hidden' : '';
    right.style.visibility = middle.width && right.getBoundingClientRect().left - 5 < middle.right ? 'hidden' : '';
  }
  function updatePosition() {
    positions[shownMode || 'input'] = slider.valueAsNumber;
    viewer.style.setProperty('--position', slider.value + '%');
    fitLabels();
  }
  slider.oninput = updatePosition;
  new ResizeObserver(fitLabels).observe(viewer);

  // Keep the grabbed point under the pointer, even when dragging either edge.
  let grabOffset = 0;
  function pointerPercent(event) {
    const box = viewer.getBoundingClientRect();
    return 100 * (event.clientX - box.left) / box.width;
  }
  function drag(event) {
    if (!event.isPrimary || !viewer.hasPointerCapture(event.pointerId)) return;
    slider.value = pointerPercent(event) - grabOffset;
    updatePosition();
  }
  viewer.onpointerdown = event => {
    if (!event.isPrimary || event.button !== 0 || event.target.closest('button')) return;
    event.preventDefault();
    slider.focus({preventScroll: true});
    viewer.setPointerCapture(event.pointerId);
    const offset = pointerPercent(event) - slider.valueAsNumber;
    const tolerance = 100 * 12 / viewer.clientWidth;
    grabOffset = Math.abs(offset) <= Number(slider.min) + tolerance ? offset : 0;
    drag(event);
  };
  viewer.onpointermove = drag;
  slider.onkeydown = event => {
    const step = {ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1}[event.key];
    if (!step) return;
    event.preventDefault();
    slider.value = slider.valueAsNumber + step;
    updatePosition();
  };
  $('zoom').onclick = () => {
    const on = document.querySelector('.stack').classList.toggle('zoomed');
    $('zoom').setAttribute('aria-pressed',String(on));
    $('zoom').textContent=on?'1×':'2×';
  };
  function choose(i) {
    index = (i+scenes.length)%scenes.length;
    render();
  }
  const cards = scenes.map((s,i) => {
    const button = document.createElement('button');
    const img = new Image();
    img.alt = '';
    img.loading = 'lazy';
    img.src = imagePath(s, 'thumb', false);
    img.style.setProperty('--focus-y', (s.focusY ?? 50) + '%');
    if (s.settlement) button.title = label(s) + ' · ' + s.settlement;
    button.append(img,text('span',label(s)));
    button.onclick = () => choose(i);
    $('strip').append(button);
    return button;
  });
  tabs.forEach(tab => tab.onclick = () => {mode=tab.dataset.mode;render();});
  $('prev').onclick = () => choose(index-1);
  $('next').onclick = () => choose(index+1);
  function footprint(s, selectedMode) {
    const fp = s.footprint;
    $('footprint-overlay').hidden = selectedMode !== 'registration' || !fp;
    if (!fp || selectedMode !== 'registration') return;
    const {dx, dy, width, height, outline} = fp;
    const unit = (value, pos, neg) => Math.abs(value).toFixed(3) + ' ' + (value < 0 ? neg : pos);
    $('shift-label').textContent = unit(dx,'E','W')+'  ·  '+unit(dy,'S','N');
    const original = outline.map((point,i) => {
      const t = 4*i/outline.length, j = Math.floor(t), f = t-j;
      return [[f,0],[1,f],[1-f,1],[0,1-f]][j];
    });
    // The complete source extent initially fills the nominal S2 grid.
    // Magnify all displacements by the same factor, including the center
    // vector. Only the diagram is exaggerated. The raster swipe is 1:1.
    const delta = outline.map(([x,y],i) => [x-original[i][0],y-original[i][1]]);
    const max = Math.max(Math.hypot(dx/width,dy/height),...delta.flat().map(Math.abs));
    const scale = Math.max(1,Math.min(100,Math.floor(.16/(max||1))));
    $('offset-scale').textContent = 'Offsets ×'+scale;
    const control = $('alignment');
    function preview() {
      const fraction = Number(control.value)/100;
      const gain = fraction*scale;
      $('applied').textContent = control.value+'%';
      $('footprint-after').setAttribute('points', original.map(([x,y],i) =>
        [(x+gain*delta[i][0])*100,(y+gain*delta[i][1])*100].join(',')).join(' '));
      const arrow = $('shift-line');
      arrow.setAttribute('x2',50+100*gain*dx/width);
      arrow.setAttribute('y2',50+100*gain*dy/height);
      arrow.style.display = gain && (dx || dy) ? '' : 'none';
    }
    control.oninput = preview;
    control.value = 100;
    preview();
  }
  async function render() {
    const current = ++generation;
    const s = scenes[index];
    const infrared = nir && s.hasNir;
    const selectedMode = mode;
    const compare = selectedMode === 'input';
    const modeSpec = modes[selectedMode];
    const [a,b,c,left,middle,right,note] = compare ? modeSpec : [modeSpec[0], modeSpec[1], null, modeSpec[2], '', modeSpec[3], modeSpec[4]];
    const files = (compare ? [a,b,c] : [a,b]).map(view => imagePath(s, view, infrared));
    const images = files.map(src => {
      const img = new Image();
      img.src = src;
      return img.decode();
    });
    try { await Promise.all(images); }
    catch {
      if (current !== generation) return;
      if (infrared) {
        nir = false;
        return render();
      }
      $('description').textContent='This image could not load. Select another scene or retry.';
      return;
    }
    if(current!==generation)return;
    const color = infrared ? 'false color (near-infrared, red, green)' : 'natural color (RGB)';
    viewer.dataset.mode = compare ? 'compare' : 'two-way';
    slider.min = compare ? halfStrip : 0;
    slider.max = 100 - Number(slider.min);
    slider.value = positions[selectedMode];
    viewer.style.setProperty('--half-strip', slider.min + '%');
    slider.setAttribute('aria-label', compare ? 'Move the aligned SPOT strip' : 'Set boundary between ' + left + ' and ' + right);
    $('center-image').hidden = !compare;
    $('before').src = files[0];
    if (compare) $('center-image').src = files[1];
    $('after').src = compare ? files[2] : files[1];
    $('before').alt = label(s)+' – '+left+', '+color;
    $('center-image').alt = label(s)+' – '+middle+', '+color;
    $('after').alt = label(s)+' – '+right+', '+color+(s.landmark ? '. '+s.landmark : '');
    $('bands').hidden = $('band-key').hidden = !s.hasNir;
    bandButtons.forEach(button => button.setAttribute('aria-pressed',
      String(button.dataset.band === (infrared ? 'nir' : 'rgb'))));
    cards.forEach((card, i) => {
      const img = card.querySelector('img');
      const path = imagePath(scenes[i], 'thumb', infrared);
      if (img.getAttribute('src') !== path) img.src = path;
    });
    // A band switch must not reset the footprint slider or re-announce
    // unchanged scene metadata.
    if (shownScene === s && shownMode === selectedMode) return;
    if (shownScene !== s) renderManifest(s);
    shownScene = s;
    shownMode = selectedMode;
    $('preview-source').textContent = {
      input: 'The published pair combines Sentinel-2 on the left with aligned SPOT in the center. Native SPOT is on the right.',
      registration: 'Both views show SPOT before color matching. The orange contours are guides.',
      radiometry: 'The published target is the aligned SPOT image on the right.'
    }[selectedMode];
    viewer.style.setProperty('--focus-y', (s.focusY ?? 50) + '%');
    for (const [id, caption] of [['left',left], ['middle',middle], ['right',right]]) {
      const [name, scale] = caption.split(' · ');
      $(id).textContent = name;
      if (scale) $(id).append(text('span', ' · ' + scale));
    }
    updatePosition();
    $('description').textContent = s.landmark && compare ? s.landmark+' '+note : note;
    $('id').textContent = s.id;
    $('coords').textContent = coord(s.lat,'N','S')+'  '+coord(s.lon,'E','W');
    const badge = $('scene');
    badge.textContent = label(s);
    if (selectedMode === 'registration' && s.footprint && s.shift > 0) {
      const {dx,dy,width,height} = s.footprint;
      const arrow = text('span','→');
      arrow.setAttribute('aria-hidden','true');
      arrow.style.transform = 'rotate('+Math.atan2(dy/height,dx/width)+'rad)';
      badge.replaceChildren(arrow,text('span',fmt(s.shift,' LR px')));
    }
    footprint(s, selectedMode);
    const decision = {
      nearest_tight: 'The closest Tight visit in time. Included at the default cutoff.',
      nearest_balanced: 'The closest Balanced visit. No Tight visit qualified. Included at the default cutoff.',
      best_available: 'All 16 visits fall in Review. This pair stays available below the default cutoff.'
    };
    let explanation = decision[s.selectionReason] || '';
    if (s.qualityCategory === 'review' && s.proxyMae > 0.030) {
      explanation += ' Its four-band proxy MAE of ' + fmt(s.proxyMae, '', 5) + ' exceeds the Balanced limit of 0.030.';
    }
    $('pair-quality').textContent = explanation;
    $('counter').textContent = String(index+1).padStart(2,'0')+' / '+String(scenes.length).padStart(2,'0');
    cards.forEach((card,i) => card.setAttribute('aria-pressed',String(i===index)));
    tabs.forEach(tab => tab.setAttribute('aria-pressed',String(tab.dataset.mode===selectedMode)));
    const details = [
      ['Sentinel-2 date', s.lrDate],['SPOT date',s.hrDate],
      ['Shift applied',fmt(s.shift,' LR px')],
      selectedMode==='registration' ? ['Residual shift',fmt(s.residualBefore)+' → '+fmt(s.residual,' LR px')] :
      selectedMode==='radiometry' ? ['Proxy spectral angle',fmt(s.samBefore,'°',3)+' → '+fmt(s.samAfter,'°',3)] :
        ['Clear overlap',fmt(s.clear * 100,'%',1)]
    ];
    $('detail').replaceChildren(...details.map(([title,value])=>{
      const div = document.createElement('div');
      div.append(text('dt',title),text('dd',value));
      return div;
    }));
  }
  render();
}

// A local script keeps the comparisons available in an offline checkout.
const data = window.WORLDSTRAT_DATA;
if (data?.scenes?.length) {
  const years = [...new Set(data.scenes.map(s => s.lrDate?.slice(0,4)).filter(Boolean))].sort();
  if (years.length) $('sentinel-years').textContent = years.join(', ');
  renderQuality(data);
  renderResults(data);
  explorer(data.scenes);
} else {
  $('description').textContent='The scene index is missing. Regenerate the exhibit to restore it.';
}
