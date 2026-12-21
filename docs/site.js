'use strict';

const $ = id => document.getElementById(id);
const modes = {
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

function renderResults(data) {
  const highlights = $('selection-note');
  if (data.curated) {
    highlights.textContent = 'Selected examples · ' + data.scenes.length + ' training pairs that passed all checks · Same day or one day apart';
    highlights.hidden = false;
  }
  const total = data.count.toLocaleString('en');
  $('stage').textContent = data.stage === 'pilot' ? 'Pilot results' : 'Full baseline · Experimental';
  $('coverage').textContent = (data.curated ? 'The results below cover the entire dataset. ' : '') + 'We compared ' + data.candidates.toLocaleString('en') +
    ' Sentinel-2 observations and kept one for each of ' + total + ' SPOT scenes. The medians below compare the images at Sentinel-2 resolution before and after alignment.';
  const metrics = [
    ['Baseline · residual shift', 'Sentinel-2 pixels · lower is better', data.medianResidualBefore, data.medianResidualAfter, ''],
    ['Baseline · image correlation', 'Normalized · higher is better', data.medianNccBefore, data.medianNccAfter, ''],
    ['Baseline · spectral angle', 'Degrees · lower is better', data.medianSamBefore, data.medianSamAfter, '°']
  ];
  for (const [title, hint, a, b, unit] of metrics) {
    const item = document.createElement('article');
    item.className = 'metric';
    const direction = text('p', hint);
    direction.className = 'direction';
    const value = document.createElement('div');
    value.className = 'value';
    value.append(text('span', fmt(a,unit) + ' → '), text('strong', fmt(b,unit)));
    item.append(text('h3', title), direction, value);
    $('metrics').append(item);
  }
  if ([data.medianAreaMaeBefore, data.medianAreaMaeAfter].every(Number.isFinite)) {
    $('pixels').textContent = 'We also checked the stored pixels. After area averaging to the Sentinel-2 grid, the median four-band absolute error changed from ' +
      data.medianAreaMaeBefore.toFixed(7) + ' for raw SPOT values divided by 10,000 to ' + data.medianAreaMaeAfter.toFixed(7) +
      ' for the corrected targets. This comparison uses the same clear pixels, including those used for calibration.';
  }
  $('quality').textContent = 'Before back-projection, we could measure local shifts in ' + data.measured.toLocaleString('en') +
    ' scenes. Missing measurements are excluded from the medians. ' + data.passed.toLocaleString('en') +
    ' of ' + total + ' pairs passed all checks, including at least 90% clear overlap, a gap of at most 40 days, a median residual of at most one SPOT pixel, a 90th percentile residual of at most half a Sentinel-2 pixel and a spectral angle of at most 2°. The other pairs are flagged.';
  const projection = data.projection;
  const projectionReady = projection && Number.isFinite(projection.maeBefore) && Number.isFinite(projection.maeAfter);
  $('projection-tab').hidden = !projectionReady;
  $('projection-summary').hidden = !projectionReady;
  if (projectionReady) {
    $('projection-copy').textContent = 'After averaging the saved targets to the Sentinel-2 grid, the median four-band error fell from ' +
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

function explorer(scenes) {
  let index = 0, mode = 'input', generation = 0;
  const tabs = Array.from(document.querySelectorAll('[data-mode]'));
  const viewer = $('viewer');
  const slider = $('slider');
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
    img.src = s.path+'-thumb.webp';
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
    const hasProjection = Boolean(window.WORLDSTRAT_DATA?.projection && Number.isFinite(window.WORLDSTRAT_DATA.projection.maeAfter) && s.path);
    const selectedMode = mode === 'projection' && !hasProjection ? 'input' : mode;
    const modeSpec = selectedMode === 'input' && hasProjection
      ? ['lr', 'projected', 'Sentinel-2 · 10 m', 'Back-projected SPOT · 1.5 m', 'Drag to compare the original Sentinel-2 pixels with the back-projected target. Both images use the same color stretch.']
      : selectedMode === 'radiometry' && hasProjection
      ? ['before', 'projected', 'Raw registered SPOT', 'Back-projected', 'Compare registered SPOT values divided by 10,000 with the full correction, including Sentinel-2 color transfer. Both views use the same stretch.']
      : modes[selectedMode];
    const [a,b,left,right,note] = modeSpec;
    const files = [a,b].map(suffix => s.path+'-'+suffix+'.webp');
    const images = files.map(src => {
      const img = new Image();
      img.src = src;
      return img.decode();
    });
    try { await Promise.all(images); }
    catch {
      if(current===generation) $('description').textContent='This image could not load. Select another scene or retry.';
      return;
    }
    if(current!==generation)return;
    $('before').src = files[0];
    $('after').src = files[1];
    $('before').alt = label(s)+' – '+left;
    $('after').alt = label(s)+' – '+right+(s.landmark ? '. '+s.landmark : '');
    $('left').textContent = left;
    $('right').textContent = right;
    $('description').textContent = selectedMode === 'input' && s.landmark
      ? s.landmark+' Drag to compare the original input with the aligned target at the same color stretch.'
      : note;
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
    const flags = {
      limited_clear_area: 'limited clear area', temporal_gap: 'date gap',
      uncertain_registration: 'uncertain registration', uncertain_radiometry: 'uncertain radiometry',
      median_shift: 'median shift', local_shift: 'local shift', spectral_angle: 'spectral angle',
      cloud_model_error: 'cloud mask', date_mismatch: 'date mismatch'
    };
    const reasons = (s.flags || []).map(k => flags[k] || k.replaceAll('_',' '));
    $('pair-quality').textContent = s.passed ? 'This pair passed all baseline checks.' :
      'The baseline flagged this pair' + (reasons.length ? ' for ' + reasons.join(', ') : '') + '.';
    $('counter').textContent = String(index+1).padStart(2,'0')+' / '+String(scenes.length).padStart(2,'0');
    cards.forEach((card,i) => card.setAttribute('aria-pressed',String(i===index)));
    tabs.forEach(tab => tab.setAttribute('aria-pressed',String(tab.dataset.mode===selectedMode)));
    const details = [
      ['Sentinel-2 date', s.lrDate],['SPOT date',s.hrDate],
      ['Shift applied',fmt(s.shift,' LR px')],
      selectedMode==='registration' ? ['Residual shift',fmt(s.residualBefore)+' → '+fmt(s.residual,' LR px')] :
      selectedMode==='projection' ? ['Clear RGBN area MAE',fmt(s.projectionBefore,'',7)+' → '+fmt(s.projectionAfter,'',7)] :
      hasProjection ? ['Projected angle · clear pixels',fmt(s.projectionSamAfter,'°',4)] :
        ['Spectral angle',fmt(s.samBefore,'°',4)+' → '+fmt(s.samAfter,'°',4)]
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
  $('after').src = data.projection && Number.isFinite(data.projection.maeAfter) ? 'images/00-projected.webp' : 'images/00-after.webp';
  const years = [...new Set(data.scenes.map(s => s.lrDate?.slice(0,4)).filter(Boolean))].sort();
  if (years.length) $('sentinel-years').textContent = years.join(', ');
  renderResults(data);
  if(data.benchmarks) study(data.benchmarks);
  explorer(data.scenes);
} else {
  $('description').textContent='The scene index is missing. Regenerate the exhibit to restore it.';
}
