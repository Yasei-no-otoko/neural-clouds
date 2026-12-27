const $ = (id) => document.getElementById(id);
for (const compare of document.querySelectorAll('.pair input')) {
  function updateCompare() {
    compare.parentNode.style.setProperty('--seam', compare.value + '%');
    compare.setAttribute('aria-valuetext', compare.value + ' percent ' + compare.dataset.left);
  }
  compare.oninput = updateCompare;
  updateCompare();
}

const chapters = [...document.querySelectorAll('nav a')];
function chapter() {
  const i = chapters.findLastIndex(
    (a) => document.querySelector(a.hash).getBoundingClientRect().top <= innerHeight * 0.32
  );
  chapters.forEach((a, j) => a.toggleAttribute('aria-current', j === Math.max(i, 0)));
}
addEventListener('scroll', chapter, { passive: true });
chapter();

// A vertical cut on the plane containing the daytime sun. Two metres per texel.
// R is the eroded density. G is the shader's square-root encoded optical depth.
async function cutaway() {
  const data = new Uint8Array(await (await fetch('../volumes/slice.bin')).arrayBuffer());
  const canvas = $('slice'),
    ctx = canvas.getContext('2d');
  const layer = document.createElement('canvas');
  layer.width = 800;
  layer.height = 400;
  const background = layer.getContext('2d');
  const image = background.createImageData(800, 400);
  for (let i = 0; i < 800 * 400; i++) {
    const v = Math.sqrt(data[2 * i] / 255);
    image.data.set([14 + 108 * v, 36 + 135 * v, 60 + 162 * v, 255], 4 * i);
  }
  background.putImageData(image, 0, 0);
  ctx.scale(2, 2);
  const dx = Math.sqrt(1 - 0.57 ** 2),
    dy = -0.57;
  const value = (x, y, channel) => data[2 * (Math.round(y) * 800 + Math.round(x)) + channel] / 255;
  function line(x, y, endX, endY, color, width = 1, dash = []) {
    ctx.setLineDash(dash);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(endX, endY);
    ctx.stroke();
  }
  function dot(x, y, r, fill, stroke = '#19283d') {
    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  function draw() {
    ctx.drawImage(layer, 0, 0);
    const x = $('point').valueAsNumber,
      y = 230;
    const gold = '#ffcf7e';
    const farX = x + 210 * dx,
      farY = y + 210 * dy;
    const sunX = x + 308 * dx,
      sunY = y + 308 * dy;
    line(x, y, farX, farY, '#0b2441', 4);
    line(x, y, farX, farY, gold, 1.7);
    line(farX, farY, sunX - 16 * dx, sunY - 16 * dy, gold, 2, [5, 5]);
    line(farX - 7 * dy, farY + 7 * dx, farX + 7 * dy, farY - 7 * dx, gold, 2);
    dot(sunX, sunY, 10, gold);
    for (let j = 0; j < 12; j++) {
      const a = (j * Math.PI) / 6,
        c = Math.cos(a),
        s = Math.sin(a);
      line(sunX + c * 14, sunY + s * 14, sunX + c * 20, sunY + s * 20, gold, 2);
    }
    const far = 36 * value(farX, farY, 1) ** 2;
    let tau = far,
      seed = 0.837;
    for (let i = 0; i < 5; i++) {
      const lo = 16.8 * i * i,
        hi = 16.8 * (i + 1) * (i + 1);
      const t = (lo + (hi - lo) * seed) / 2;
      const sx = x + dx * t,
        sy = y + dy * t;
      tau += 0.072 * (hi - lo) * value(sx, sy, 0);
      dot(sx, sy, 5.5, gold);
      seed = (seed + 0.61803399) % 1;
    }
    // The white pointer ends at the actual shading point.
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x - 25 * dx - 10 * dy, y - 25 * dy + 10 * dx);
    ctx.lineTo(x - 25 * dx + 10 * dy, y - 25 * dy - 10 * dx);
    ctx.closePath();
    ctx.fillStyle = '#fff';
    ctx.fill();
    ctx.stroke();
    ctx.font = '500 23px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = gold;
    ctx.fillText('420 m', farX + 26, farY + 30);
    const trans = 100 * Math.exp(-tau);
    $('transmission').value = trans < 0.1 ? '< 0.1%' : trans.toFixed(1) + '%';
    $('point').setAttribute('aria-valuetext', $('transmission').value + ' sunlight remaining');
  }
  $('point').oninput = draw;
  await document.fonts.ready;
  draw();
}
cutaway().catch(() => {
  $('transmission').value = 'Unavailable';
});

function network() {
  const compact = window.innerWidth < 620;
  const svg = $('diagram');
  const labels = [
    'Sun depth',
    'Nearby light',
    'Wider light',
    'Surface distance',
    'Density',
    'Altitude',
    'View to sun angle',
    'Sun elevation',
    'Slope to sun',
    'View-ray slope',
    'Vertical slope',
    'Local cover',
  ];
  const xs = compact ? [143, 213, 275, 340] : [182, 319, 450, 564];
  const h = compact ? 410 : 402;
  const width = compact ? 368 : 620;
  const y = (i, layer = 0) => h / 2 + (layer === 0 ? (i - 5.5) * 28 : (i - 3.5) * 34) + 12;
  const outputs = [
    { name: 'Sun', y: h / 2 - 44, color: '#ffcf7e' },
    { name: 'Sky', y: h / 2 + 56, color: '#92d3ff' },
  ];
  svg.setAttribute('viewBox', '0 0 ' + width + ' ' + h);
  const tags = [];
  const add = (name, attrs, label = '') =>
    tags.push(
      '<' +
        name +
        ' ' +
        Object.entries(attrs)
          .map(([k, v]) => k + '="' + v + '"')
          .join(' ') +
        '>' +
        label +
        '</' +
        name +
        '>'
    );
  const title = (s, x, cy) =>
    add(
      'text',
      { x, y: cy, 'text-anchor': 'middle', fill: '#a5bed6', 'font-size': compact ? 12 : 14 },
      s
    );
  title('Inputs', xs[0] - 41, 31);
  title(compact ? 'Layer 1' : 'Hidden layer 1', xs[1], 31);
  title(compact ? 'Layer 2' : 'Hidden layer 2', xs[2], 31);
  title('Outputs', xs[3], 31);
  for (let layer = 0; layer < 3; layer++) {
    for (let j = 0; j < (layer === 0 ? labels.length : 8); j++) {
      for (let k = 0; k < (layer === 2 ? outputs.length : 8); k++) {
        add('line', {
          x1: xs[layer],
          y1: y(j, layer),
          x2: xs[layer + 1],
          y2: layer === 2 ? outputs[k].y : y(k, layer + 1),
          stroke: layer === 2 ? outputs[k].color + '90' : '#89bef44d',
          'stroke-width': 1,
        });
      }
    }
  }
  for (let i = 0; i < labels.length; i++) {
    add(
      'text',
      { x: xs[0] - 16, y: y(i) + 4.8, 'font-size': compact ? 12.8 : 15, 'text-anchor': 'end' },
      labels[i]
    );
    for (let l = 0; l < (i < 8 ? 3 : 1); l++)
      add('circle', {
        cx: xs[l],
        cy: y(i, l),
        r: compact ? 5 : 6,
        fill: l ? '#29557c' : '#b5dcff',
        stroke: '#b5dcff',
        'stroke-width': 1.6,
      });
  }
  for (const output of outputs) {
    add('circle', { cx: xs[3], cy: output.y, r: 8, fill: output.color });
    title(output.name, xs[3], output.y + 30);
  }
  svg.innerHTML = tags.join('');
}
network();
matchMedia('(max-width:619px)').addEventListener('change', network);
fetch('benchmark.json')
  .then((r) => r.json())
  .then((b) => {
    $('base-time').textContent = b.direct.toFixed(3) + ' ms';
    $('net-time').textContent = b.neural.toFixed(3) + ' ms';
    $('extra').textContent = (b.overhead > 0 ? '+' : '') + b.overhead.toFixed(1) + '%';
    for (const [i, test] of b.sunset.entries()) {
      $('sun-median-' + i).textContent = test.median.toFixed(2) + ' ms';
      $('sun-p95-' + i).textContent = test.p95.toFixed(2) + ' ms';
    }
  });
fetch('results.json')
  .then((r) => r.json())
  .then((r) => {
    $('mae').textContent = r.mae.toFixed(3);
    $('constant').textContent = r.constant.toFixed(3);
  });
