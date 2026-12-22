'use strict';

// Keep the first frame available for a closer look, including on touchscreens.
for (const picture of document.querySelectorAll('figure picture')) {
  const still = picture.querySelector('source[media="(prefers-reduced-motion: reduce)"]');
  if (!still) continue;
  const toggle = document.createElement('button');
  toggle.className = 'animation-toggle';
  let playing = !window.matchMedia(still.media).matches;
  function setPlayback() {
    still.media = playing ? 'not all' : 'all';
    toggle.textContent = playing ? 'Show still image' : 'Play comparison';
  }
  toggle.onclick = () => {
    playing = !playing;
    setPlayback();
  };
  setPlayback();
  picture.after(toggle);
}

// The text, links and examples also work without scripts or a network connection.
for (const pre of document.querySelectorAll('pre')) {
  const box = document.createElement('div');
  box.className = 'snippet';
  const tools = document.createElement('div');
  tools.className = 'code-tools';
  tools.textContent =
    (pre.querySelector('code')?.className || pre.className).replace('language-', '') || 'Shell';
  const button = document.createElement('button');
  button.textContent = 'Copy';
  button.setAttribute('aria-live', 'polite');
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(pre.textContent);
      button.textContent = 'Copied';
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(pre);
      button.textContent = 'Selected · copy manually';
    }
    setTimeout(() => {
      button.textContent = 'Copy';
    }, 2400);
  };
  tools.append(button);
  pre.replaceWith(box);
  box.append(tools, pre);
}

const links = Array.from(document.querySelectorAll('.toc a'));
function highlight() {
  const atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
  const active = atEnd
    ? links.at(-1)
    : links
        .filter((a) => document.getElementById(a.hash.slice(1)).getBoundingClientRect().top <= 100)
        .pop() || links[0];
  for (const link of links) {
    if (link === active) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('scroll', highlight, { passive: true });
highlight();

const fieldQuery = document.getElementById('field-query');
if (fieldQuery) {
  const groups = Array.from(document.querySelectorAll('#fields details'), (group) => ({
    group,
    rows: Array.from(group.querySelectorAll('tbody tr')),
    wasOpen: group.open,
  }));
  const feedback = document.getElementById('field-count');
  fieldQuery.closest('label').hidden = false;
  let filtering = false;
  fieldQuery.oninput = () => {
    const query = fieldQuery.value.trim().toLowerCase();
    let matches = 0;
    for (const entry of groups) {
      const { group, rows } = entry;
      if (!filtering) entry.wasOpen = group.open;
      const categoryMatches = group.querySelector('summary').textContent.toLowerCase().includes(query);
      let found = false;
      for (const row of rows) {
        row.hidden = !categoryMatches && !row.textContent.toLowerCase().includes(query);
        if (!row.hidden) {
          found = true;
          matches++;
        }
      }
      group.hidden = !found;
      group.open = query ? found : entry.wasOpen;
    }
    filtering = Boolean(query);
    feedback.textContent = !query
      ? ''
      : matches
        ? matches + (matches === 1 ? ' matching row' : ' matching rows')
        : 'No matching fields';
  };
  const initialField = new URLSearchParams(location.search).get('field');
  if (initialField) {
    fieldQuery.value = initialField;
    fieldQuery.oninput();
  }
}

const slider = document.getElementById('tolerance');
if (slider) {
  const series = Array.from(document.querySelectorAll('.threshold [data-counts]'), (row) => ({
    row,
    counts: JSON.parse(row.dataset.counts),
  }));
  function update() {
    const value = Number(slider.value);
    const label = value.toFixed(2) + ' LR px';
    document.getElementById('reading').textContent = label;
    slider.setAttribute('aria-valuetext', label);
    for (const { row, counts } of series) {
      const count = counts[Math.round(value / Number(slider.step)) - 1];
      const percent = (100 * count) / Number(slider.dataset.total);
      row.querySelector('strong').textContent = count.toLocaleString('en') + ' · ' + percent.toFixed(1) + '%';
      row.querySelector('i').style.width = percent + '%';
    }
  }
  slider.oninput = update;
  update();
  slider.disabled = false;
}

// Keyboard navigation and the small-screen chapter drawer.
const menuButton = document.querySelector('.menu-button');
const chapters = document.getElementById('chapters');
function toggleMenu(open) {
  document.body.classList.toggle('menu-open', open);
  menuButton.setAttribute('aria-expanded', open);
  document.querySelector('main').inert = open;
  if (open) chapters.querySelector('[aria-current]').focus();
}
menuButton.onclick = () => toggleMenu(!document.body.classList.contains('menu-open'));
document.addEventListener('click', (event) => {
  if (
    document.body.classList.contains('menu-open') &&
    !menuButton.contains(event.target) &&
    (!chapters.contains(event.target) || event.target.closest('a'))
  ) {
    toggleMenu(false);
  }
});
matchMedia('(max-width: 880px)').addEventListener('change', () => toggleMenu(false));
const mobileOutline = document.querySelector('.mobile-outline');
mobileOutline.onclick = (event) => {
  if (event.target.closest('a')) mobileOutline.open = false;
};

// A local index keeps search available on a file:// copy of the handbook.
const dialog = document.getElementById('search-dialog');
const query = document.getElementById('query');
const results = document.getElementById('results');
const entries = window.HANDBOOK_SEARCH;
const findButton = document.querySelector('.find');
const normalized = (text) => text.toLowerCase().replace(/[-_‑]/g, ' ');
let current = 0;
function selectEntry(index) {
  const size = results.querySelectorAll('a').length;
  if (!size) return;
  current = (index + size) % size;
  results.querySelector('.chosen')?.classList.remove('chosen');
  const link = results.children[current];
  link.classList.add('chosen');
  link.scrollIntoView({ block: 'nearest' });
}
function listResults() {
  results.replaceChildren();
  const phrase = normalized(query.value.trim());
  const words = phrase.split(/\s+/);
  const hits = [];
  for (const [url, page, title, body] of entries) {
    const heading = normalized(page + ' ' + title);
    const text = normalized(body);
    if (!phrase && url.includes('#')) continue;
    if (!words.every((word) => heading.includes(word) || text.includes(word))) continue;
    const rank =
      Number(heading.includes(phrase)) * 10 +
      Number(text.includes(phrase)) * 3 +
      words.filter((word) => heading.includes(word)).length;
    const start = Math.max(0, text.indexOf(phrase) - 32);
    const snippet =
      (start ? '…' : '') + body.slice(start, start + 130) + (body.length > start + 130 ? '…' : '');
    // Field hits open the matching rows, including collapsed diagnostic groups.
    const term = query.value.trim();
    const field =
      url === 'manifest.html#fields' &&
      term.length > 2 &&
      /^[a-z0-9_]+$/i.test(term) &&
      body.toLowerCase().includes(term.toLowerCase());
    const href = field ? 'manifest.html?field=' + encodeURIComponent(term) + '#fields' : url;
    hits.push({
      url: href,
      heading: url.includes('#') ? page + ' › ' + title : page,
      rank: rank + (field && term.includes('_') ? 20 : 0),
      snippet,
    });
  }
  for (const hit of hits.sort((a, b) => b.rank - a.rank).slice(0, 15)) {
    const link = document.createElement('a');
    link.href = hit.url;
    link.textContent = hit.heading;
    const description = document.createElement('span');
    description.textContent = hit.snippet;
    link.append(description);
    link.addEventListener('click', () => dialog.close());
    results.append(link);
  }
  if (!hits.length) {
    const none = document.createElement('p');
    none.textContent = 'No matches. Try a field name, a sensor or a step in the build.';
    results.append(none);
  }
  selectEntry(0);
}
function openSearch() {
  toggleMenu(false);
  dialog.showModal();
  query.value = '';
  listResults();
  query.focus();
}
if (/Mac|iPad|iPhone/.test(navigator.platform)) findButton.querySelector('kbd').textContent = '⌘ K';
findButton.onclick = openSearch;
query.oninput = listResults;
query.onkeydown = (event) => {
  if (event.key === 'Enter') {
    event.preventDefault();
    results.querySelector('a.chosen')?.click();
  }
  if (['ArrowDown', 'ArrowUp'].includes(event.key)) {
    event.preventDefault();
    selectEntry(current + (event.key === 'ArrowDown' ? 1 : -1));
  }
};
dialog.onclick = (event) => {
  if (event.target === dialog) dialog.close();
};
document.addEventListener('keydown', (event) => {
  if (event.key.toLowerCase() === 'k' && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    if (dialog.open) dialog.close();
    else openSearch();
  } else if (event.key === 'Escape' && document.body.classList.contains('menu-open')) {
    toggleMenu(false);
    menuButton.focus();
  }
});
