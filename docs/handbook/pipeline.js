(() => {
  const inputs = document.querySelector('.ws-lr');
  const targets = document.querySelector('.ws-hr');
  const result = document.getElementById('footprint-result');
  // Half-meter units make all boundaries exact, even at partial pixels.
  const overlap = (coarse, fine) =>
    Math.max(0, Math.min(20 * (coarse + 1), 3 * (fine + 1)) - Math.max(20 * coarse, 3 * fine));
  for (let k = 0; k < 400; k++) targets.append(document.createElement('i'));

  function select(index) {
    const row = Math.floor(index / 3);
    const col = index % 3;
    targets.style.setProperty('--row', (row * 100) / 3 + '%');
    targets.style.setProperty('--col', (col * 100) / 3 + '%');
    let full = 0,
      partial = 0;
    Array.from(inputs.children).forEach((button, i) => button.setAttribute('aria-pressed', i === index));
    Array.from(targets.children).forEach((pixel, k) => {
      const area = overlap(row, Math.floor(k / 20)) * overlap(col, k % 20);
      if (area === 9) full++;
      else if (area > 0) partial++;
      pixel.style.background = 'rgba(36, 79, 224,' + area / 9 + ')';
    });
    result.textContent =
      'Cell ' +
      (index + 1) +
      ' covers ' +
      full +
      ' full and ' +
      partial +
      ' partial SPOT pixels. Total area stays at 100 m².';
  }

  for (let i = 0; i < 9; i++) {
    const cell = document.createElement('button');
    cell.textContent = i + 1;
    cell.setAttribute('aria-label', 'Input cell ' + (i + 1));
    cell.onclick = () => select(i);
    inputs.append(cell);
  }
  select(4);
})();
