'use strict';

const $ = id => document.getElementById(id);
const modes = {
  match: ['lr', 'matched', 'Sentinel-2 · 10 m', 'Aligned SPOT · 10 m', 'Drag across the landmarks. The baseline SPOT target is averaged onto the Sentinel-2 grid before back-projection. Both views use the same color stretch.'],
  input: ['lr', 'after', 'Sentinel-2 · 10 m', 'SPOT · 1.5 m', 'Drag to compare the observed input with the aligned SPOT target. Both use the same display stretch.'],
  registration: ['initial', 'registered', 'Original footprint', 'Registered footprint', 'Swipe across the image to check roads and boundaries against fixed orange Sentinel-2 edges. The diagram magnifies the shift of the SPOT footprint. Its arrow shows the correction at the scene center.'],
  radiometry: ['before', 'after', 'Raw registered SPOT', 'Harmonized SPOT', 'Both views use the registered SPOT footprint. The left view shows raw digital numbers divided by 10,000.'],
  projection: ['after', 'projected', 'Baseline harmonized', 'Back-projected', 'Compare the previous scene-wide calibration with local Sentinel-2 color transfer and back-projection. Both use the same SPOT registration and display stretch.']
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
  // The release notes and evaluation counts refer to the full v1.1.0 build.
  if (data.stage === 'pilot' || !stats) {
    $('benchmark').hidden = true;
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

function renderResults(data) {
  const highlights = $('selection-note');
  if (data.curated) {
    highlights.textContent = 'Selected examples · ' + data.scenes.length + ' training pairs · Same day or one day apart';
    highlights.hidden = false;
  }
  const total = data.count.toLocaleString('en');
  $('stage').textContent = (data.stage === 'pilot' ? 'Pilot' : 'Full release') +
    (data.version ? ' · v' + data.version : '') + ' · Before and after';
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
  const projection = data.projection;
  const projectionReady = projection && Number.isFinite(projection.maeBefore) && Number.isFinite(projection.maeAfter);
  $('projection-tab').hidden = !projectionReady;
  $('projection-summary').hidden = !projectionReady;
  if (projectionReady) {
    $('projection-copy').textContent = (projection.scope === 'gallery' ? 'These measurements cover the eight gallery examples. ' : '') + 'After averaging the saved targets to the Sentinel-2 grid, the median four-band error fell from ' +
      fmt(projection.maeBefore, '', 7) + ' to ' + fmt(projection.maeAfter, '', 7) + ' on clear pixels. The median spectral angle fell from ' +
      fmt(projection.samBefore, '°', 4) + ' to ' + fmt(projection.samAfter, '°', 4) + '. Mean absolute error decreased in ' +
      projection.improved.toLocaleString('en') + ' of ' + projection.measured.toLocaleString('en') +
      ' scenes. The median cosine similarity of fine detail to the baseline was ' + fmt(projection.detailCosine, '', 3) + '.';
  }
}

function study(panels) {
  const tabs = Array.from(document.querySelectorAll('[data-panel]'));
  const descriptions = {
    color: 'training scenes. We kept the baseline’s full-scene registration fixed and fitted each color correction on separate blocks from those used for scoring.',
    fusion: 'training scenes. We used the same registration and coarse color correction on each SPOT source. Detail cosine measures how closely adjacent-pixel differences follow the published SPOT image. A smooth 6 m image can score well on color while losing fine detail.',
    geometry: 'training scenes. Each matcher saw the same fit blocks. We measured the shift on withheld patches in Sentinel-2 pixels and applied the same type of affine color correction throughout.',
    validation: 'validation scenes. We rotated the held-out blocks five times with baseline registration fixed, then averaged each scene’s scores. The per-scene choice uses the lowest error on separate tuning blocks in each rotation.'
  };
  function draw(key) {
    const {n, rows} = panels[key];
    tabs.forEach(b => b.setAttribute('aria-pressed',String(b.dataset.panel === key)));
    $('protocol').textContent = 'Median results across ' + n + ' ' + descriptions[key];
    const spatial = key === 'geometry';
    const detail = key === 'fusion';
    $('unit').textContent = detail ? 'Detail ↑' : spatial ? 'Shift · px' : 'Angle · °';
    const max = Math.max(...rows.map(row => row[1]));
    const chart = [...rows].sort((a,b) => detail ? b[1]-a[1] : a[1]-b[1]).map(([method,value,mae]) => {
      const tr = document.createElement('tr');
      const label = text('th',method);
      label.scope='row';
      const cell = document.createElement('td');
      const meter = document.createElement('div');
      meter.className='meter';
      const rule = document.createElement('div');
      rule.className='rule';
      rule.style.setProperty('--extent', (100*value/(max||1))+'%');
      meter.append(rule, text('span',value.toFixed(spatial||detail?3:2)));
      cell.append(meter);
      tr.append(label,cell,text('td',mae.toFixed(5)));
      return tr;
    });
    $('bars').replaceChildren(...chart);
  }
  tabs.forEach(b => b.onclick = () => draw(b.dataset.panel));
  if(panels.fresh) {
    const [base,candidate] = panels.fresh.rows;
    $('confirmation').textContent = 'We repeated the comparison on '+panels.fresh.n+
      ' additional validation scenes outside the training and earlier validation footprints. With the same registration, the median error was '+
      base[2].toFixed(5)+' for robust affine correction and '+candidate[2].toFixed(5)+
      ' for coarse quadratic correction with local adjustments. The corresponding spectral angles were '+
      fmt(base[1],'°')+' and '+fmt(candidate[1],'°')+'.';
  }
  draw('color');
  $('study').hidden=false;
}

function renderManifest(s) {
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
  $('cover-panel').hidden = !s.cover;
  if (!s.cover) return;
  const map = $('cover-map');
  map.hidden = !s.cover.map;
  if (s.cover.map) {
    map.src = s.path + '-cover.png';
    map.alt = 'WorldCover on the Sentinel-2 grid for ' + s.id;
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
  let mode = 'match', generation = 0, shownScene, shownMode;
  const tabs = Array.from(document.querySelectorAll('[data-mode]'));
  const viewer = $('viewer');
  const slider = $('slider');
  const bandButtons = Array.from(document.querySelectorAll('[data-band]'));
  const cycle = $('band-cycle');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let cycling = !reducedMotion.matches, nir = false, timer;
  const imagePath = (s, view, infrared) =>
    s.path + '-' + view + (infrared && s.hasNir ? '-nir' : '') + '.webp';

  function scheduleCycle() {
    const action = cycling ? 'Pause' : 'Play';
    $('cycle-action').textContent = action;
    cycle.classList.toggle('paused', !cycling);
    cycle.title = action + ' automatic color changes every 10 seconds';
    cycle.setAttribute('aria-label', cycle.title);
    if (!cycling || document.hidden || !scenes[index].hasNir) {
      clearTimeout(timer);
      timer = null;
      return;
    }
    // Browsing through scenes or comparison modes keeps the same ten-second cycle.
    if (timer != null) return;
    timer = setTimeout(() => {
      timer = null;
      nir = !nir;
      render();
    }, 10000);
  }
  cycle.onclick = () => {
    cycling = !cycling;
    scheduleCycle();
  };
  bandButtons.forEach(button => button.onclick = () => {
    cycling = false;
    scheduleCycle();
    nir = button.dataset.band === 'nir';
    render();
  });
  document.addEventListener('visibilitychange', scheduleCycle);
  reducedMotion.addEventListener('change', () => {
    cycling = !reducedMotion.matches;
    scheduleCycle();
  });
  slider.oninput = () => viewer.style.setProperty('--split',slider.value+'%');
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
    const hasProjection = Boolean(window.WORLDSTRAT_DATA?.projection && Number.isFinite(window.WORLDSTRAT_DATA.projection.maeAfter) && s.path);
    const selectedMode = mode === 'projection' && !hasProjection ? 'input' : mode;
    const modeSpec = selectedMode === 'input' && hasProjection
      ? ['lr', 'projected', 'Sentinel-2 · 10 m', 'Back-projected SPOT · 1.5 m', 'Drag to compare the original Sentinel-2 pixels with the back-projected target. Both images use the same color stretch.']
      : selectedMode === 'radiometry' && hasProjection
      ? ['before', 'projected', 'Raw registered SPOT', 'Back-projected', 'Compare registered SPOT values divided by 10,000 with the full correction, including Sentinel-2 color transfer. Both views use the same stretch.']
      : modes[selectedMode];
    const [a,b,left,right,note] = modeSpec;
    const files = [a,b].map(view => imagePath(s, view, infrared));
    const images = files.map(src => {
      const img = new Image();
      img.src = src;
      return img.decode();
    });
    try { await Promise.all(images); }
    catch {
      if (current !== generation) return;
      if (infrared) {
        cycling = false;
        nir = false;
        scheduleCycle();
        return render();
      }
      $('description').textContent='This image could not load. Select another scene or retry.';
      return;
    }
    if(current!==generation)return;
    const color = infrared ? 'false color (near-infrared, red, green)' : 'natural color (RGB)';
    $('before').src = files[0];
    $('after').src = files[1];
    $('before').alt = label(s)+' – '+left+', '+color;
    $('after').alt = label(s)+' – '+right+', '+color+(s.landmark ? '. '+s.landmark : '');
    $('bands').hidden = $('band-key').hidden = !s.hasNir;
    bandButtons.forEach(button => button.setAttribute('aria-pressed',
      String(button.dataset.band === (infrared ? 'nir' : 'rgb'))));
    cards.forEach((card, i) => {
      const img = card.querySelector('img');
      const path = imagePath(scenes[i], 'thumb', infrared);
      if (img.getAttribute('src') !== path) img.src = path;
    });
    scheduleCycle();
    if (cycling && s.hasNir) {
      // Only prefetch the opposite side of the color cycle for this comparison.
      for (const view of [a, b]) {
        const next = new Image();
        next.fetchPriority = 'low';
        next.src = imagePath(s, view, !infrared);
      }
    }
    // A band switch must not reset the footprint slider or re-announce the
    // same caption and metadata every ten seconds.
    if (shownScene === s && shownMode === selectedMode) return;
    shownScene = s;
    shownMode = selectedMode;
    viewer.style.setProperty('--focus-y', (s.focusY ?? 50) + '%');
    $('left').textContent = left;
    $('right').textContent = right;
    const hint = selectedMode === 'match'
      ? 'Both sides use the 10 m grid before back-projection. Choose Full detail for the 1.5 m target.'
      : 'Drag to compare the original input with the aligned target at the same color stretch.';
    $('description').textContent = s.landmark && ['match','input'].includes(selectedMode)
      ? s.landmark+' '+hint : note;
    renderManifest(s);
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
      selectedMode==='match' ? ['Baseline area MAE · RGBN',fmt(s.areaMae,'',5)] :
      selectedMode==='registration' ? ['Residual shift',fmt(s.residualBefore)+' → '+fmt(s.residual,' LR px')] :
      selectedMode==='projection' ? ['Clear RGBN area MAE',fmt(s.projectionBefore,'',7)+' → '+fmt(s.projectionAfter,'',7)] :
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
  if(data.benchmarks) study(data.benchmarks);
  explorer(data.scenes);
} else {
  $('description').textContent='The scene index is missing. Regenerate the exhibit to restore it.';
}
