// Interactive WCSP demo: real tiles, real outputs, step by step.
// BCSS layers come from the Deliverable 7 dev runs (data_lam8, c2_both_256_refine, kc_g);
// PanNuke panels are cropped from docs/deliverable7/pannuke_breast_examples.png.
(function () {
  var root = document.getElementById('demo-app');
  if (!root) return;
  var reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

  var BCSS_CLASSES = [
    { k: 'T', name: 'Tumor', c: '#dc2828' },
    { k: 'I', name: 'Inflammatory', c: '#28a028' },
    { k: 'S', name: 'Stroma', c: '#3c5adc' },
    { k: 'N', name: 'Necrosis', c: '#f0c81e' },
    { k: 'O', name: 'Other', c: '#e678c8' }
  ];
  var PN_CLASSES = [
    { k: 'Neo', name: 'Neoplastic', c: '#e34948' },
    { k: 'Inf', name: 'Inflammatory', c: '#2a78d6' },
    { k: 'Con', name: 'Connective', c: '#1baf7a' },
    { k: 'Dead', name: 'Dead', c: '#55554f' },
    { k: 'Epi', name: 'Normal epithelial', c: '#eeaa1b' }
  ];

  function sets(s) { return s.split('').map(function (ch) { return 'TISNO'.indexOf(ch); }); }

  var DATA = {
    bcss: {
      label: 'BCSS · tissue',
      base: 'assets/project/demo/bcss/',
      overlay: 0.58,
      classes: BCSS_CLASSES,
      note: 'Breast cancer tissue, BCSS dev set. Tiles where presence + cluster helps most.',
      tiles: [
        { dir: 'tile1', sp: 192, acc: [80.7, 80.8, 84.5, 96.3], set: ['TSO', 'TSO', 'TSO', 'TS'], truth: 'TS' },
        { dir: 'tile2', sp: 205, acc: [80.6, 81.7, 85.5, 94.0], set: ['TSO', 'TSO', 'TSO', 'TS'], truth: 'TS' },
        { dir: 'tile3', sp: 193, acc: [90.5, 91.1, 90.9, 100.0], set: ['SN', 'SN', 'SN', 'S'], truth: 'S' },
        { dir: 'tile4', sp: 220, acc: [80.6, 80.3, 80.2, 88.5], set: ['TSO', 'TSO', 'TSO', 'TS'], truth: 'TS' }
      ],
      steps: [
        { title: 'Tissue', text: 'A 256 px tile of H&E-stained breast tissue.', layer: null },
        { title: 'U-Net', text: 'The network labels every pixel. Mostly right, but it adds a class that is not there.', layer: 'unet', m: 0 },
        { title: 'Smooth pixels', text: 'Pixel WCSP makes neighbours agree. Borders tidy up, the wrong region stays.', layer: 'pixel', m: 1 },
        { title: 'Superpixels', text: 'SLIC groups similar pixels; each group takes one label.', layer: 'cluster', edges: true, m: 2 },
        { title: 'Presence', text: 'Rare class sets cost more, so the extra class is dropped from the whole tile.', layer: 'presence_cluster', m: 3 }
      ]
    },
    pannuke: {
      label: 'PanNuke · cells',
      base: 'assets/project/demo/pannuke/',
      overlay: 1,
      classes: PN_CLASSES,
      note: 'Breast test images. Three biggest gains and the biggest loss.',
      tiles: [
        { dir: 'img1', before: 20, after: 21, total: 21, changed: 1 },
        { dir: 'img2', before: 26, after: 32, total: 39, changed: 8 },
        { dir: 'img3', before: 11, after: 18, total: 20, changed: 10 },
        { dir: 'img4', before: 2, after: 1, total: 3, changed: 1, loss: true }
      ],
      steps: [
        { title: 'Tissue', text: 'A 256 px breast patch with many nuclei.', layer: null },
        { title: 'HoVer-Net', text: 'The network finds each nucleus and votes one type per nucleus.', layer: 'voting', m: 0 },
        { title: 'Type-set WCSP', text: 'Type sets that are rare in breast tissue cost more. Outlined nuclei changed type.', layer: 'wcsp', m: 1 }
      ]
    }
  };

  var state = { ds: 'bcss', tile: 0, step: 0, truth: false, timer: null };
  var $ = function (sel) { return root.querySelector(sel); };
  var stage = $('.stage'), stepsEl = $('.demo-steps'), thumbs = $('.thumbs');

  function src(name) {
    var d = DATA[state.ds], t = d.tiles[state.tile];
    var ext = state.ds === 'pannuke' || name === 'image' ? '.jpg' : '.png';
    return d.base + t.dir + '/' + name + ext;
  }

  function addLayer(name, cls, opacity, animate) {
    var img = new Image();
    img.src = src(name);
    img.alt = '';
    img.className = 'layer ' + (cls || '');
    img.style.opacity = opacity;
    if (animate && !reduced) img.classList.add('reveal');
    stage.appendChild(img);
    return img;
  }

  function drawStage(animate) {
    var d = DATA[state.ds], s = d.steps[state.step];
    var old = stage.querySelectorAll('.layer');
    addLayer('image', 'base', 1, false);
    if (state.truth) addLayer('truth', '', d.overlay, false);
    else if (s.layer) {
      addLayer(s.layer, '', d.overlay, animate);
      if (s.edges) addLayer('superpixels', 'edges', 0.75, animate);
    }
    if (animate && !reduced) {
      var scan = document.createElement('div');
      scan.className = 'scan';
      stage.appendChild(scan);
      setTimeout(function () { scan.remove(); }, 1000);
    }
    setTimeout(function () { old.forEach(function (o) { o.remove(); }); }, animate && !reduced ? 900 : 0);
    stage.setAttribute('aria-label', d.label + ', ' + (state.truth ? 'pathologist labels' : s.title));
  }

  function chips(d, t, s) {
    var box = $('.chips');
    box.innerHTML = '';
    if (state.ds !== 'bcss') { box.parentNode.hidden = true; return; }
    box.parentNode.hidden = false;
    var cur = s.m == null ? [] : sets(t.set[s.m]);
    var prev = s.m ? sets(t.set[s.m - 1]) : cur;
    d.classes.forEach(function (c, i) {
      var on = cur.indexOf(i) >= 0, dropped = !on && prev.indexOf(i) >= 0;
      if (!on && !dropped) return;
      var el = document.createElement('span');
      el.className = 'chip' + (dropped ? ' dropped' : '');
      el.innerHTML = '<i style="background:' + c.c + '"></i>' + c.name + (dropped ? ' <em>dropped</em>' : '');
      box.appendChild(el);
    });
    if (!cur.length) box.innerHTML = '<span class="muted">No labels yet</span>';
    $('.truthset').textContent = 'True: ' + sets(t.truth).map(function (i) { return d.classes[i].name; }).join(', ');
  }

  function metric(d, t, s) {
    var num = $('.metric .num'), bar = $('.metric .bar i'), lbl = $('.metric .lbl'), sub = $('.metric .sub');
    var v, text, subText, frac;
    if (s.m == null) {
      text = '—'; frac = 0; subText = 'Pick a step to see the score';
    } else if (state.ds === 'bcss') {
      v = t.acc[s.m]; frac = v / 100; text = v.toFixed(1) + '%';
      var dv = v - t.acc[0];
      subText = s.m === 0 ? 'U-Net baseline' : (dv >= 0 ? '+' : '') + dv.toFixed(1) + ' points vs. U-Net';
    } else {
      v = s.m === 0 ? t.before : t.after; frac = v / t.total; text = v + ' of ' + t.total;
      subText = s.m === 0 ? 'Nuclei with the right type' : (t.changed + (t.changed === 1 ? ' nucleus' : ' nuclei') + ' changed · ' + (t.loss ? 'this one got worse' : '+' + (t.after - t.before) + ' right'));
    }
    lbl.textContent = state.ds === 'bcss' ? 'Pixel accuracy, this tile' : 'Right nucleus type, this image';
    num.textContent = text;
    sub.textContent = subText;
    sub.classList.toggle('bad', !!(t.loss && s.m === 1));
    bar.style.width = (100 * frac).toFixed(1) + '%';
  }

  function render(animate) {
    var d = DATA[state.ds], t = d.tiles[state.tile], s = d.steps[state.step];
    stepsEl.querySelectorAll('li').forEach(function (li, i) {
      li.classList.toggle('done', i < state.step);
      li.classList.toggle('on', i === state.step);
      li.setAttribute('aria-current', i === state.step ? 'step' : 'false');
    });
    $('.step-text').textContent = s.text;
    thumbs.querySelectorAll('button').forEach(function (b, i) { b.classList.toggle('on', i === state.tile); });
    drawStage(animate);
    chips(d, t, s);
    metric(d, t, s);
    $('.demo-note').textContent = d.note;
    $('.play').textContent = state.timer ? 'Pause' : (state.step === d.steps.length - 1 ? 'Replay' : 'Play');
  }

  function build() {
    var d = DATA[state.ds];
    root.querySelectorAll('.tab').forEach(function (b) {
      b.classList.toggle('on', b.dataset.ds === state.ds);
      b.setAttribute('aria-selected', b.dataset.ds === state.ds);
    });
    stepsEl.innerHTML = '';
    d.steps.forEach(function (s, i) {
      var li = document.createElement('li');
      li.innerHTML = '<button type="button"><span class="n">0' + (i + 1) + '</span>' + s.title + '</button>';
      li.firstChild.addEventListener('click', function () { stop(); go(i); });
      stepsEl.appendChild(li);
    });
    thumbs.innerHTML = '';
    d.tiles.forEach(function (t, i) {
      var b = document.createElement('button');
      b.type = 'button';
      b.setAttribute('aria-label', 'Example ' + (i + 1) + (t.loss ? ' (a loss)' : ''));
      b.innerHTML = '<img src="' + d.base + t.dir + '/image.jpg" alt="">' + (t.loss ? '<span>loss</span>' : '');
      b.addEventListener('click', function () { stop(); state.tile = i; state.step = 0; render(false); play(); });
      thumbs.appendChild(b);
    });
    $('.legend').innerHTML = d.classes.map(function (c) {
      return '<span><i style="background:' + c.c + '"></i>' + c.name + '</span>';
    }).join('') + (state.ds === 'pannuke' ? '<span><i class="ring"></i>Changed by WCSP</span>' : '');
  }

  function go(i) {
    var n = DATA[state.ds].steps.length;
    state.step = Math.max(0, Math.min(n - 1, i));
    state.truth = false;
    $('.truth').setAttribute('aria-pressed', 'false');
    render(true);
  }

  function stop() { clearInterval(state.timer); state.timer = null; }
  function play() {
    stop();
    var n = DATA[state.ds].steps.length;
    if (state.step === n - 1) { state.step = 0; render(false); }
    state.timer = setInterval(function () {
      if (state.step >= n - 1) { stop(); render(false); return; }
      go(state.step + 1);
    }, 1900);
    render(false);
  }

  root.querySelectorAll('.tab').forEach(function (b) {
    b.addEventListener('click', function () {
      stop(); state.ds = b.dataset.ds; state.tile = 0; state.step = 0; state.truth = false;
      build(); render(false); play();
    });
  });
  $('.play').addEventListener('click', function () { if (state.timer) { stop(); render(false); } else play(); });
  $('.prev').addEventListener('click', function () { stop(); go(state.step - 1); });
  $('.next').addEventListener('click', function () { stop(); go(state.step + 1); });
  $('.truth').addEventListener('click', function () {
    stop();
    state.truth = !state.truth;
    this.setAttribute('aria-pressed', String(state.truth));
    render(false);
  });
  root.addEventListener('keydown', function (e) {
    if (e.key === 'ArrowRight') { stop(); go(state.step + 1); }
    if (e.key === 'ArrowLeft') { stop(); go(state.step - 1); }
  });

  build();
  render(false);

  // Start once, the first time the demo scrolls into view.
  if (!reduced && 'IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (en) {
      if (en[0].isIntersecting) { io.disconnect(); setTimeout(play, 500); }
    }, { threshold: 0.45 });
    io.observe(root);
  }
})();
