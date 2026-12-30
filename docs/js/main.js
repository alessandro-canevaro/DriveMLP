(() => {
  'use strict';

  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const hasIO = 'IntersectionObserver' in window;

  // The HTML tables are both the chart data and the no-JavaScript fallback.
  const tableRows = (table) => Array.from(table.tBodies[0].rows, (tr) => ({
    cells: Array.from(tr.cells, (td) => td.textContent.trim()),
    ours: tr.classList.contains('ours'),
    data: tr.dataset,
  }));
  const signed = (d) => `${d >= 0 ? '+' : '\u2212'}${Math.abs(d).toFixed(2)}`;

  const observe = (nodes, callback, options) => {
    if (!hasIO) { nodes.forEach((n) => callback(n)); return; }
    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) { io.unobserve(entry.target); callback(entry.target); }
      });
    }, options);
    nodes.forEach((n) => io.observe(n));
  };

  const SVGNS = 'http://www.w3.org/2000/svg';
  const svgEl = (tag, attrs, parent) => {
    const node = document.createElementNS(SVGNS, tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
    if (parent) parent.appendChild(node);
    return node;
  };
  const whenVisible = (node, callback, threshold = 0.3) => {
    if (reduceMotion || !hasIO) callback(node); else observe([node], callback, { threshold });
  };

  // Reveal on scroll
  const revealNodes = Array.from(document.querySelectorAll('.reveal'));
  if (reduceMotion || !hasIO) revealNodes.forEach((n) => n.classList.add('in'));
  else observe(revealNodes, (n) => n.classList.add('in'), { threshold: 0.12 });
  document.documentElement.classList.add('js');

  // Count-up stats (final values stay in the HTML; animate only if they are still below the fold)
  const statsEl = document.getElementById('stats');
  if (!reduceMotion && hasIO && statsEl && statsEl.getBoundingClientRect().top > window.innerHeight * 0.5) {
    const counts = Array.from(statsEl.querySelectorAll('[data-count]'), (node) => {
      const text = node.textContent.trim();
      return { node, value: Number(text), decimals: (text.split('.')[1] || '').length };
    });
    const setCounts = (p) => counts.forEach(({ node, value, decimals }) => {
      node.textContent = (value * p).toFixed(decimals);
    });
    let settled = false;
    const onScroll = () => { if (statsEl.getBoundingClientRect().top < 0) settle(); };
    const settle = () => {
      if (settled) return;
      settled = true;
      window.removeEventListener('scroll', onScroll);
      setCounts(1);
    };
    setCounts(0);
    window.addEventListener('scroll', onScroll, { passive: true });
    observe([statsEl], () => {
      if (settled) return;
      settled = true;
      window.removeEventListener('scroll', onScroll);
      const start = performance.now();
      const duration = 1100;
      const tick = (now) => {
        const t = Math.min(1, (now - start) / duration);
        setCounts(1 - Math.pow(1 - t, 3));
        if (t < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    }, { threshold: 0.4 });
  }

  // Glass nav gains a border and shadow once the page leaves the top
  const nav = document.querySelector('.topnav');
  if (nav) {
    const syncNav = () => nav.classList.toggle('scrolled', window.scrollY > 8);
    syncNav();
    window.addEventListener('scroll', syncNav, { passive: true });
  }

  // Interactive bubble chart: Val14-R vs inference frequency (log scale), circle area = parameter count
  const bubbleHost = document.getElementById('bubble-chart');
  const speedTable = document.getElementById('speed-table');
  const hz = (ms) => 1000 / ms;
  const planners = speedTable ? tableRows(speedTable).map(({ cells, ours, data }) => ({
    full: cells[0], name: data.short || cells[0], above: 'labelAbove' in data, ours,
    ms: Number(cells[1]), params: Number(cells[2]), score: Number(cells[3]),
  })) : [];
  if (bubbleHost && planners.length) {
    const overview = speedTable.cloneNode(true);
    overview.removeAttribute('id');
    overview.caption.textContent += ' Frequency is 1000 divided by the inference time.';
    overview.tHead.rows[0].cells[1].insertAdjacentHTML('afterend', '<th>Frequency (Hz)</th>');
    planners.forEach((p, i) => {
      const cell = overview.tBodies[0].rows[i].insertCell(2);
      const frequency = Math.round(hz(p.ms));
      cell.innerHTML = p.ours ? `<strong>${frequency}</strong>` : frequency;
    });
    document.getElementById('bubble-data').replaceChildren(overview);

    const describe = (p) => `${p.full}: Val14-R ${p.score.toFixed(2)}, ${p.ms.toFixed(2)} ms per step `
      + `(${Math.round(hz(p.ms))} Hz), ${p.params.toFixed(2)} M parameters`;
    // Grow circles left to right so DriveMLP lands last
    const growOrder = planners.slice().sort((a, b) => b.ms - a.ms);

    bubbleHost.innerHTML = '';
    const plot = document.createElement('div');
    plot.className = 'bc-plot';
    const tip = document.createElement('div');
    tip.className = 'bc-tip';
    tip.setAttribute('aria-hidden', 'true');
    bubbleHost.appendChild(plot);
    let svg = null;
    let points = [];
    let active = null;
    let lastWidth = 0;

    const hideTip = () => {
      if (active) active.g.classList.remove('is-active');
      active = null;
      plot.classList.remove('has-active');
      tip.classList.remove('show');
    };
    const showTip = (pt) => {
      if (active && active !== pt) active.g.classList.remove('is-active');
      active = pt;
      pt.g.classList.add('is-active');
      plot.classList.add('has-active');
      const p = pt.data;
      tip.innerHTML = `<strong>${p.full}</strong>`
        + `<span class="k">Val14-R</span><b>${p.score.toFixed(2)}</b><br>`
        + `<span class="k">Latency</span><b>${p.ms.toFixed(2)} ms</b> &middot; ${Math.round(hz(p.ms))} Hz<br>`
        + `<span class="k">Params</span><b>${p.params.toFixed(2)} M</b>`;
      const tw = tip.offsetWidth;
      const th = tip.offsetHeight;
      const W = plot.clientWidth;
      const left = Math.max(4, Math.min(W - tw - 4, pt.cx - tw / 2));
      let top = pt.cy - pt.r - th - 10;
      if (top < 0) top = pt.cy + pt.r + 10;
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
      tip.classList.add('show');
    };

    const draw = () => {
      const W = Math.round(plot.clientWidth);
      if (!W) return;
      lastWidth = W;
      const narrow = W < 460;
      const H = Math.round(Math.min(370, Math.max(270, W * 0.54)));
      const m = { l: narrow ? 44 : 54, r: 14, t: 14, b: narrow ? 44 : 50 };
      const pw = W - m.l - m.r;
      const ph = H - m.t - m.b;
      const lx0 = Math.log10(5);
      const lx1 = Math.log10(500);
      const y0 = 75;
      const y1 = 89;
      const x = (v) => m.l + ((Math.log10(v) - lx0) / (lx1 - lx0)) * pw;
      const y = (s) => m.t + (1 - (s - y0) / (y1 - y0)) * ph;
      const k = Math.max(5.5, Math.min(13, pw * 0.024));

      hideTip();
      tip.style.left = '';
      if (svg) svg.remove();
      svg = svgEl('svg', {
        width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'group',
        'aria-label': 'Interactive chart: nuPlan Val14-Reactive score versus inference frequency; circle area is the parameter count',
      });
      svg.style.height = `${H}px`;

      const grid = svgEl('g', { class: 'bc-grid' }, svg);
      for (let s = 76; s <= 88; s += 2) {
        svgEl('line', { x1: m.l, x2: W - m.r, y1: y(s), y2: y(s) }, grid);
        svgEl('text', { class: 'bc-tick', x: m.l - 8, y: y(s) + 4, 'text-anchor': 'end' }, svg).textContent = s;
      }
      const xTicks = narrow ? [5, 10, 50, 100, 500] : [5, 10, 20, 50, 100, 200, 500];
      xTicks.forEach((t) => {
        svgEl('line', { class: 'bc-tickmark', x1: x(t), x2: x(t), y1: H - m.b, y2: H - m.b + 5 }, svg);
        svgEl('text', { class: 'bc-tick', x: x(t), y: H - m.b + 19, 'text-anchor': 'middle' }, svg).textContent = t;
      });
      svgEl('line', { class: 'bc-axis', x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }, svg);
      svgEl('line', { class: 'bc-axis', x1: m.l, x2: m.l, y1: m.t, y2: H - m.b }, svg);
      svgEl('text', { class: 'bc-title', x: m.l + pw / 2, y: H - 8, 'text-anchor': 'middle' }, svg)
        .textContent = 'Inference frequency (Hz, log scale)';
      svgEl('text', {
        class: 'bc-title', x: 0, y: 0, 'text-anchor': 'middle',
        transform: `translate(13 ${m.t + ph / 2}) rotate(-90)`,
      }, svg).textContent = 'Val14-R score';

      plot.appendChild(svg);
      points = planners.map((p) => {
        const cx = x(hz(p.ms));
        const cy = y(p.score);
        const r = k * Math.sqrt(p.params);
        const g = svgEl('g', {
          class: `bc-pt${p.ours ? ' ours' : ''}`, tabindex: 0, role: 'img', 'aria-label': describe(p),
        }, svg);
        g.style.setProperty('--d', `${growOrder.indexOf(p) * 140}ms`);
        svgEl('circle', { class: 'bc-hit', cx, cy, r: Math.max(r, 20) }, g);
        if (p.ours) svgEl('circle', { class: 'bc-halo', cx, cy, r }, g);
        svgEl('circle', { class: 'bc-dot', cx, cy, r }, g);
        const label = svgEl('text', {
          class: 'bc-label', x: cx, y: p.above ? cy - r - 8 : cy + r + 17,
          'text-anchor': 'middle', 'font-size': narrow ? 12 : 13.5,
        }, g);
        label.textContent = p.name;
        const half = label.getComputedTextLength() / 2;
        label.setAttribute('x', Math.max(m.l + half + 2, Math.min(W - half - 2, cx)));
        const pt = { g, cx, cy, r, data: p };
        g.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') showTip(pt); });
        g.addEventListener('pointerleave', (e) => {
          if (e.pointerType !== 'mouse' || active !== pt) return;
          const focused = points.find((q) => q.g === document.activeElement);
          if (focused) showTip(focused); else hideTip();
        });
        g.addEventListener('focus', () => showTip(pt));
        g.addEventListener('blur', () => { if (active === pt) hideTip(); });
        g.addEventListener('click', () => showTip(pt));
        return pt;
      });
      plot.appendChild(tip);
    };

    draw();
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && active) { active.g.blur(); hideTip(); }
    });
    document.addEventListener('pointerdown', (e) => {
      if (active && !plot.contains(e.target)) hideTip();
    });
    const ready = () => plot.classList.add('is-ready');
    if (reduceMotion || !hasIO) ready(); else observe([plot], ready, { threshold: 0.35 });
    if ('ResizeObserver' in window) {
      let raf = 0;
      new ResizeObserver(() => {
        cancelAnimationFrame(raf);
        raf = requestAnimationFrame(() => { if (Math.round(plot.clientWidth) !== lastWidth) draw(); });
      }).observe(plot);
    }
  }

  // Training-strategy bar chart
  const chart = document.getElementById('barchart');
  const trainingTable = chart && document.getElementById(chart.dataset.source);
  if (trainingTable) {
    const card = document.getElementById('chart-card');
    const tabs = Array.from(card.querySelectorAll('[role="tab"]'));
    const rows = tableRows(trainingTable);
    const bar = (mode, label, value) => `
      <div class="bar-line"><span class="sr-only">${label}: </span><div class="bar-bg"><div class="bar ${mode}" style="--v:${value}"></div></div><span class="bar-val">${value}</span></div>`;
    let started = false;
    const activate = (tab) => {
      tabs.forEach((t) => {
        t.setAttribute('aria-selected', String(t === tab));
        t.tabIndex = t === tab ? 0 : -1;
      });
      chart.setAttribute('aria-labelledby', tab.id);
      started = true;
      const col = 1 + 2 * tabs.indexOf(tab);
      chart.classList.remove('is-ready');
      chart.innerHTML = rows.map(({ cells, ours, data }) => `
        <div class="bar-row${ours ? ' ours' : ''}">
          <div class="bar-label">${data.short || cells[0]}</div>
          <div class="bar-tracks">
            ${bar('nr', 'Non-reactive', cells[col])}
            ${bar('r', 'Reactive', cells[col + 1])}
          </div>
        </div>`).join('');
      void chart.offsetWidth;
      requestAnimationFrame(() => chart.classList.add('is-ready'));
    };
    tabs.forEach((tab, i) => {
      tab.addEventListener('click', () => activate(tab));
      tab.addEventListener('keydown', (e) => {
        const next = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: tabs.length - 1 }[e.key];
        if (next === undefined) return;
        e.preventDefault();
        const target = tabs[(next + tabs.length) % tabs.length];
        target.focus();
        activate(target);
      });
    });
    card.querySelector('.tabs').hidden = false;
    card.querySelector('.legend').hidden = false;
    chart.hidden = false;
    card.querySelector('.data-details').open = false;
    const start = () => { if (!started) activate(tabs[0]); };
    if (reduceMotion || !hasIO) start(); else observe([card], start, { threshold: 0.25 });
  }

  // Grouped bar charts: hover, tap or focus a group for exact scores; legend entries toggle series
  const GB_SERIES = [
    { name: 'DriveMLP', mode: 'NR', cls: 'mlp' },
    { name: 'DriveMLP', mode: 'R', cls: 'mlp r' },
    { name: 'Diffusion Planner', mode: 'NR', cls: 'dp' },
    { name: 'Diffusion Planner', mode: 'R', cls: 'dp r' },
  ];
  const GB_CFG = {
    noise: {
      rows: ['&sigma;<sub>acc</sub>', '&mu;<sub>steer</sub>', '&sigma;<sub>steer</sub>'],
      rowNames: ['sigma acc', 'mu steer', 'sigma steer'],
      ref: 'no noise',
    },
    dataeff: { xTitle: 'Training samples', ref: 'full data' },
  };
  document.querySelectorAll('.gb-chart[data-chart]').forEach((host) => {
    const cfg = GB_CFG[host.dataset.chart];
    const table = document.getElementById(host.dataset.source);
    if (!cfg || !table) return;
    const source = tableRows(table).map(({ cells }) => ({
      x: cells[0].split('/').map((part) => part.trim()),
      v: cells.slice(1).map(Number),
    }));
    const ref = source[0].v;
    const on = GB_SERIES.map(() => true);
    const groupTitle = (g) => (cfg.rows
      ? cfg.rows.map((r, i) => `${r} ${g.x[i]}`).join(' &middot; ')
      : `${cfg.xTitle}: ${g.x[0]}`);
    const groupLabel = (g) => (cfg.rows
      ? cfg.rowNames.map((r, i) => `${r} ${g.x[i]}`).join(', ')
      : `${cfg.xTitle} ${g.x[0]}`);

    host.innerHTML = '';
    host.setAttribute('role', 'group');
    host.setAttribute('aria-label', `Interactive chart: ${table.caption.textContent}`);

    const legend = document.createElement('div');
    legend.className = 'gb-legend';
    host.appendChild(legend);

    const plot = document.createElement('div');
    plot.className = 'gb-plot';
    plot.style.setProperty('--n', source.length);
    plot.style.setProperty('--gb-y', cfg.rows ? '54px' : '34px');
    let ticks = '';
    let lines = '';
    for (let t = 0; t <= 100; t += 20) {
      ticks += `<span style="--t:${t}">${t}</span>`;
      if (t) lines += `<i class="gb-gl" style="--t:${t}"></i>`;
    }
    plot.innerHTML = '<p class="gb-ytitle" aria-hidden="true">Val14 score</p>'
      + `<div class="gb-body"><div class="gb-yaxis" aria-hidden="true">${ticks}</div>`
      + `<div class="gb-area">${lines}<div class="gb-groups"></div></div></div>`;
    host.appendChild(plot);

    const xaxis = document.createElement('div');
    xaxis.className = 'gb-xaxis';
    xaxis.setAttribute('aria-hidden', 'true');
    xaxis.style.setProperty('--n', source.length);
    xaxis.style.setProperty('--gb-y', plot.style.getPropertyValue('--gb-y'));
    (cfg.rows || ['']).forEach((r, ri) => {
      xaxis.insertAdjacentHTML('beforeend', `<span class="gb-xrow">${r}</span>`
        + source.map((g) => `<span>${g.x[ri]}</span>`).join(''));
    });
    if (cfg.xTitle) xaxis.insertAdjacentHTML('beforeend', `<span class="gb-xtitle">${cfg.xTitle}</span>`);
    host.appendChild(xaxis);

    const tip = document.createElement('div');
    tip.className = 'bc-tip gb-tip';
    tip.setAttribute('aria-hidden', 'true');
    plot.appendChild(tip);

    const groupsEl = plot.querySelector('.gb-groups');
    const groups = source.map((g, gi) => {
      const el = document.createElement('div');
      el.className = 'gb-group';
      el.tabIndex = 0;
      el.setAttribute('role', 'img');
      el.setAttribute('aria-label', `${groupLabel(g)}. `
        + GB_SERIES.map((s, si) => `${s.name} ${s.mode} ${g.v[si].toFixed(2)}`).join(', '));
      const slots = GB_SERIES.map((s, si) => {
        const slot = document.createElement('div');
        slot.className = 'gb-slot';
        slot.innerHTML = (gi ? `<i class="gb-ghost ${s.cls}" style="--v:${ref[si]}"></i>` : '')
          + `<i class="gb-bar ${s.cls}" style="--v:${g.v[si]};--d:${gi * 90 + si * 45}ms"></i>`;
        el.appendChild(slot);
        return slot;
      });
      groupsEl.appendChild(el);
      return { el, g, gi, slots };
    });

    let active = null;
    const hideTip = () => {
      if (active) active.el.classList.remove('is-active');
      active = null;
      plot.classList.remove('has-active');
      tip.classList.remove('show');
    };
    const showTip = (grp) => {
      if (active && active !== grp) active.el.classList.remove('is-active');
      active = grp;
      grp.el.classList.add('is-active');
      plot.classList.add('has-active');
      const rows = GB_SERIES.map((s, si) => {
        if (!on[si]) return '';
        const d = grp.g.v[si] - ref[si];
        return `<i class="gb-sw ${s.cls}"></i><span>${s.name} ${s.mode}</span><b>${grp.g.v[si].toFixed(2)}</b>`
          + (grp.gi ? `<em class="${d < -5 ? 'big' : ''}">${signed(d)}</em>` : '<em></em>');
      }).join('');
      tip.innerHTML = `<strong>${groupTitle(grp.g)}</strong><div class="gb-tip-grid">${rows}</div>`
        + `<small>${grp.gi ? `Change vs. ${cfg.ref}` : `Reference: ${cfg.ref}`}</small>`;
      const pr = plot.getBoundingClientRect();
      const gr = grp.el.getBoundingClientRect();
      const tw = tip.offsetWidth;
      let left = gr.right - pr.left + 8;
      if (left + tw > pr.width) left = gr.left - pr.left - tw - 8;
      if (left < 0) left = Math.max(0, Math.min(pr.width - tw, gr.left - pr.left + (gr.width - tw) / 2));
      tip.style.left = `${left}px`;
      tip.style.top = `${gr.top - pr.top}px`;
      tip.classList.add('show');
    };

    groups.forEach((grp) => {
      const { el } = grp;
      el.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') showTip(grp); });
      el.addEventListener('pointerleave', (e) => {
        if (e.pointerType !== 'mouse' || active !== grp) return;
        const focused = groups.find((q) => q.el === document.activeElement);
        if (focused) showTip(focused); else hideTip();
      });
      el.addEventListener('focus', () => showTip(grp));
      el.addEventListener('blur', () => { if (active === grp) hideTip(); });
      el.addEventListener('click', () => showTip(grp));
      el.addEventListener('keydown', (e) => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (!step) return;
        e.preventDefault();
        groups[(grp.gi + step + groups.length) % groups.length].el.focus();
      });
    });

    GB_SERIES.forEach((s, si) => {
      const key = document.createElement('button');
      key.type = 'button';
      key.className = 'gb-key';
      key.setAttribute('aria-pressed', 'true');
      key.innerHTML = `<i class="gb-sw ${s.cls}"></i>${s.name} <span>${s.mode}</span>`;
      key.addEventListener('click', () => {
        if (on[si] && on.filter(Boolean).length === 1) return;
        on[si] = !on[si];
        key.setAttribute('aria-pressed', String(on[si]));
        groups.forEach((grp) => grp.slots[si].classList.toggle('is-off', !on[si]));
        if (active) showTip(active);
      });
      legend.appendChild(key);
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && active) { active.el.blur(); hideTip(); }
    });
    document.addEventListener('pointerdown', (e) => {
      if (active && !plot.contains(e.target)) hideTip();
    });
    window.addEventListener('resize', () => {
      if (active) showTip(active);
      else tip.style.left = '';
    });
    whenVisible(plot, () => plot.classList.add('is-ready'), 0.35);
  });

  // Results tables as dot plots. Each chart reads its numbers from the table after it; the table stays available
  // under "Show the table" (and is simply shown open when JS is off).
  const driveMLP = planners.find((p) => p.ours);
  const DB_CFG = {
    sota: {
      label: 'Dumbbell chart of nuPlan scores: for each planner, a line from the non-reactive to the reactive score',
      domain: [55, 95], step: 10,
      keys: ['Non-reactive (NR)', 'Reactive (R)'],
      splits: [{ name: 'Val14', col: 1 }, { name: 'Test14-Hard', col: 3 }, { name: 'Test14', col: 5 }],
      axis: (s) => `${s.name} score`,
      row: (c, s) => {
        const a = parseFloat(c[s.col]);
        const b = parseFloat(c[s.col + 1]);
        return {
          a, b, chip: signed(b - a), cls: b - a > -4 ? 'good' : 'bad',
          aria: `${c[0]}, ${s.name}: non-reactive ${a.toFixed(2)}, reactive ${b.toFixed(2)}, change ${signed(b - a)}`,
        };
      },
    },
    backbone: {
      label: 'Dumbbell chart of Val14-Reactive scores for each encoder with its original training and with EGRL',
      domain: [74, 90], step: 5,
      keys: ['Original training', 'With EGRL'],
      ref: driveMLP && { v: driveMLP.score, key: `${driveMLP.name} (${driveMLP.score.toFixed(2)})` },
      axis: () => 'Val14-R score',
      row: (c) => {
        const a = parseFloat(c[1]);
        const b = parseFloat(c[2]);
        return {
          a, b, chip: `${c[3]}%`, cls: 'good',
          aria: `${c[0]} encoder: original ${a.toFixed(2)}, with EGRL ${b.toFixed(2)}, ${c[3]} percent`,
        };
      },
    },
    speed: {
      label: 'Lollipop chart of inference time per planner; each dot travels at the same speed and stops at its latency',
      race: true, domain: [0, 80], step: 20,
      note: 'Lower is better',
      axis: () => 'Inference time on an NVIDIA P6000 (ms)',
      row: (c) => {
        const ms = parseFloat(c[1]);
        return {
          a: 0, b: ms, chip: `${ms.toFixed(2)} ms`, cls: 'plain',
          aria: `${c[0]}: ${ms.toFixed(2)} milliseconds, ${Math.round(hz(ms))} hertz, ${c[2]} million parameters, Val14-R ${c[3]}`,
        };
      },
    },
  };
  const RACE_MS_PER_S = 30;

  document.querySelectorAll('.db-chart[data-db]').forEach((host) => {
    const cfg = DB_CFG[host.dataset.db];
    const table = document.getElementById(host.dataset.source);
    if (!cfg || !table) return;
    const details = table.closest('details');
    if (details) details.removeAttribute('open');
    const source = tableRows(table);
    const [lo, hi] = cfg.domain;
    const pos = (v) => ((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * 100;
    let split = cfg.splits ? cfg.splits[0] : null;
    let ready = false;

    host.classList.add(host.dataset.db);
    if (cfg.race) host.classList.add('race');
    host.setAttribute('role', 'group');
    host.setAttribute('aria-label', cfg.label);

    const head = document.createElement('div');
    head.className = 'db-head';
    let keys = '';
    if (cfg.keys) keys += `<span><i class="db-dot a"></i>${cfg.keys[0]}</span><span><i class="db-dot b"></i>${cfg.keys[1]}</span>`;
    if (cfg.ref) keys += `<span><i class="db-refkey"></i>${cfg.ref.key}</span>`;
    if (cfg.note) keys += `<span>${cfg.note}</span>`;
    head.innerHTML = `<div class="db-keys" aria-hidden="true">${keys}</div>`
      + (cfg.splits ? `<div class="tabs" role="group" aria-label="nuPlan split">${cfg.splits
        .map((s, i) => `<button type="button" aria-pressed="${i === 0}">${s.name}</button>`).join('')}</div>` : '')
      + (cfg.race ? '<button type="button" class="db-replay">Replay</button>' : '');
    host.appendChild(head);

    let grid = '';
    let ticks = '';
    for (let t = Math.ceil(lo / cfg.step) * cfg.step; t <= hi + 1e-9; t += cfg.step) {
      grid += `<i style="--p:${pos(t)}"></i>`;
      ticks += `<span style="--p:${pos(t)}">${t}</span>`;
    }
    const plot = document.createElement('div');
    plot.className = 'db-plot';
    plot.innerHTML = '<div class="db-body"><div class="db-grid" aria-hidden="true">'
      + `${grid}${cfg.ref ? `<b class="db-ref" style="--p:${pos(cfg.ref.v)}"></b>` : ''}</div></div>`
      + `<div class="db-axis" aria-hidden="true"><div class="db-ticks">${ticks}</div><p class="db-atitle"></p></div>`;
    host.appendChild(plot);
    const body = plot.querySelector('.db-body');
    const axisTitle = plot.querySelector('.db-atitle');

    const rows = source.map((src, i) => {
      const el = document.createElement('div');
      el.className = `db-row${src.ours ? ' ours' : ''}`;
      el.tabIndex = 0;
      el.setAttribute('role', 'img');
      el.style.setProperty('--i', i);
      el.innerHTML = `<div class="db-name">${src.cells[0]}</div>`
        + '<div class="db-track"><i class="db-seg"></i>'
        + (cfg.race ? '' : '<i class="db-dot a"></i><span class="db-val a"></span><span class="db-val b"></span>')
        + '<i class="db-dot b"></i></div><div class="db-end"><span class="db-chip"></span></div>';
      body.appendChild(el);
      const row = { el, src, q: (s) => el.querySelector(s) };
      if (cfg.race) {
        row.q('.db-dot.b').addEventListener('transitionend', (e) => {
          if (e.propertyName === 'left' && ready) el.classList.add('arrived');
        });
      }
      return row;
    });

    const update = () => {
      rows.forEach((row) => {
        const d = cfg.row(row.src.cells, split);
        const b = ready ? d.b : d.a;
        const { el } = row;
        el.style.setProperty('--a', pos(d.a).toFixed(3));
        el.style.setProperty('--b', pos(b).toFixed(3));
        el.style.setProperty('--s', pos(Math.min(d.a, b)).toFixed(3));
        el.style.setProperty('--w', Math.abs(pos(b) - pos(d.a)).toFixed(3));
        if (cfg.race) el.style.setProperty('--dur', `${(d.b / RACE_MS_PER_S).toFixed(2)}s`);
        el.classList.toggle('up', d.b >= d.a);
        el.setAttribute('aria-label', d.aria);
        const chip = row.q('.db-chip');
        chip.textContent = d.chip;
        chip.className = `db-chip ${d.cls}`;
        if (!cfg.race) {
          row.q('.db-val.a').textContent = d.a.toFixed(2);
          row.q('.db-val.b').textContent = d.b.toFixed(2);
        }
      });
      axisTitle.textContent = cfg.axis(split);
    };
    update();

    const start = () => {
      ready = true;
      update();
      plot.classList.add('is-ready');
      if (reduceMotion && cfg.race) rows.forEach((r) => r.el.classList.add('arrived'));
    };
    whenVisible(plot, start, 0.4);

    if (cfg.splits) {
      const buttons = Array.from(head.querySelectorAll('.tabs button'));
      buttons.forEach((btn, i) => btn.addEventListener('click', () => {
        buttons.forEach((x) => x.setAttribute('aria-pressed', String(x === btn)));
        split = cfg.splits[i];
        update();
      }));
    }
    if (cfg.race) {
      head.querySelector('.db-replay').addEventListener('click', () => {
        plot.classList.add('db-snap');
        ready = false;
        rows.forEach((r) => r.el.classList.remove('arrived'));
        update();
        void plot.offsetWidth;
        plot.classList.remove('db-snap');
        start();
      });
    }

    let active = null;
    const setActive = (row) => {
      if (active) active.el.classList.remove('is-active');
      active = row;
      if (row) row.el.classList.add('is-active');
      plot.classList.toggle('has-active', !!row);
    };
    rows.forEach((row, i) => {
      row.el.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') setActive(row); });
      row.el.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse' && active === row) setActive(null); });
      row.el.addEventListener('focus', () => setActive(row));
      row.el.addEventListener('blur', () => { if (active === row) setActive(null); });
      row.el.addEventListener('click', () => setActive(active === row ? null : row));
      row.el.addEventListener('keydown', (e) => {
        const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
        if (!step) return;
        e.preventDefault();
        rows[(i + step + rows.length) % rows.length].el.focus();
      });
    });
    document.addEventListener('pointerdown', (e) => { if (active && !plot.contains(e.target)) setActive(null); });
  });
  // EGRL training loop: packets travel the loop, blocks explain themselves on hover or tap,
  // and hovering a method step lights up the part of the loop it describes
  const egrlHost = document.getElementById('egrl-diagram');
  if (egrlHost) {
    const NODES = {
      data: {
        x: 96, y: 152, title: ['Human expert', 'driving dataset'],
        desc: 'Logged human driving. Each episode starts from a log, and the logged ego trajectory is the expert reference.',
        edges: ['e-ds', 'e-dr'],
      },
      sim: {
        x: 320, y: 152, title: ['Non-reactive', 'simulator'],
        desc: 'Log replay: other agents follow their recordings regardless of the ego, while the ego moves through a vehicle dynamics model.',
        edges: ['e-ds', 'e-sp', 'e-ps', 'e-sr'],
      },
      policy: {
        x: 544, y: 152, title: ['MLP', 'policy'],
        desc: 'DriveMLP maps the observed scene to low-level steering and acceleration commands.',
        edges: ['e-sp', 'e-ps', 'e-rp'],
      },
      ruler: {
        x: 320, y: 356, title: ['Trajectory distance'],
        desc: 'Compares the rolled-out ego trajectory with the expert at every step. The distance becomes a dense reward.',
        edges: ['e-sr', 'e-dr', 'e-rp'],
      },
    };
    const EDGES = {
      'e-ds': 'M152 152 H254',
      'e-sp': 'M376 138 H478',
      'e-ps': 'M488 166 H386',
      'e-sr': 'M320 208 V290',
      'e-dr': 'M96 208 V356 H254',
      'e-rp': 'M376 356 H544 V218',
    };
    const ICONS = {
      data: '<ellipse cx="0" cy="-22" rx="26" ry="8"/>'
        + [-18, -2, 14].map((y) => `<path d="M-26 ${y} a26 8 0 0 0 52 0 v12 a26 8 0 0 1 -52 0 z"/>`
          + `<circle class="eg-cut" cx="17" cy="${y + 9}" r="2.2"/>`).join(''),
      sim: '<circle class="eg-line" r="27" stroke-width="5"/><ellipse class="eg-line" rx="11" ry="27" stroke-width="3.5"/>'
        + '<path class="eg-line" d="M-27 0 H27 M-23.4 -13.5 H23.4 M-23.4 13.5 H23.4" stroke-width="3"/>',
      policy: '<rect x="-34" y="-6" width="68" height="17" rx="5"/><path d="M-21 -5 L-11 -20 H11 L22 -5 Z"/>'
        + '<path class="eg-cut" d="M-15 -8 L-8.5 -17 H-1.5 V-8 Z M2.5 -8 V-17 H9 L16 -8 Z"/>'
        + '<circle cx="-18" cy="12" r="8.5" class="eg-wheel"/><circle cx="18" cy="12" r="8.5" class="eg-wheel"/>',
      ruler: '<g transform="rotate(-38)"><rect class="eg-line" x="-34" y="-10" width="68" height="20" rx="3" stroke-width="4"/>'
        + '<path class="eg-line" d="M-22 -10 v9 M-12 -10 v6 M-2 -10 v9 M8 -10 v6 M18 -10 v9" stroke-width="3"/></g>',
    };
    const LABELS = [
      [432, 129, 'middle', ['observation']], [432, 188, 'middle', ['action']],
      [334, 244, 'start', ['Rolled-out', 'trajectory']], [175, 384, 'middle', ['Ground-truth', 'trajectory']],
      [460, 384, 'middle', ['Distance-based', 'reward']],
    ];
    // [edge, start s, end s, packet class, node pinged on arrival]
    const TIMELINE = [
      ['e-ds', 0, 0.9, 'p-log', 'sim'], ['e-sp', 1.0, 1.45, 'p-obs', 'policy'], ['e-ps', 1.55, 2.0, 'p-act', 'sim'],
      ['e-sp', 2.1, 2.55, 'p-obs', 'policy'], ['e-ps', 2.65, 3.1, 'p-act', 'sim'],
      ['e-sr', 3.3, 4.1, 'p-roll', 'ruler'], ['e-dr', 3.3, 4.1, 'p-gt', 'ruler'], ['e-rp', 4.35, 5.4, 'p-rew', 'policy'],
    ];
    const CYCLE = 6.4;
    const textLines = (x, y, anchor, lines, cls, parent) => {
      const t = svgEl('text', { class: cls, x, y, 'text-anchor': anchor }, parent);
      lines.forEach((line, i) => { svgEl('tspan', { x, dy: i ? '1.2em' : 0 }, t).textContent = line; });
      return t;
    };

    egrlHost.innerHTML = '';
    const svg = svgEl('svg', {
      viewBox: '0 34 640 386', role: 'group',
      'aria-label': 'Interactive diagram of the EGRL training loop',
    }, egrlHost);
    svgEl('defs', {}, svg).innerHTML = ['eg-arrow', 'eg-arrow-hot'].map((id) => `<marker id="${id}" viewBox="0 0 10 10" refX="1" refY="5" `
      + `markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z"/></marker>`).join('');
    const edgeEls = {};
    Object.entries(EDGES).forEach(([id, d]) => {
      edgeEls[id] = svgEl('path', { class: 'eg-edge', d, 'marker-end': 'url(#eg-arrow)' }, svg);
    });
    LABELS.forEach(([x, y, anchor, lines]) => textLines(x, y, anchor, lines, 'eg-elabel', svg));
    const nodeEls = {};
    Object.entries(NODES).forEach(([id, n]) => {
      const g = svgEl('g', {
        class: 'eg-node', tabindex: 0, role: 'img', 'aria-label': `${n.title.join(' ')}: ${n.desc}`,
        transform: `translate(${n.x} ${n.y})`,
      }, svg);
      svgEl('rect', { class: 'eg-glow', x: -62, y: -62, width: 124, height: 124, rx: 24 }, g);
      svgEl('rect', { class: 'eg-box', x: -56, y: -56, width: 112, height: 112, rx: 20 }, g);
      svgEl('g', { class: 'eg-icon' }, g).innerHTML = ICONS[id];
      if (id !== 'ruler') textLines(0, -92, 'middle', n.title, 'eg-title', g);
      nodeEls[id] = g;
    });
    const packets = TIMELINE.map(([edge, a, b, cls, target]) => {
      const g = svgEl('g', { class: `eg-packet ${cls}` }, svg);
      svgEl('circle', { r: 11, class: 'eg-halo' }, g);
      svgEl('circle', { r: 5.5 }, g);
      const path = edgeEls[edge];
      return { edge, a, b, g, target, path, len: path.getTotalLength(), pinged: false };
    });

    const note = document.createElement('p');
    note.className = 'eg-note';
    note.setAttribute('aria-live', 'polite');
    const defaultNote = 'Hover over or tap a block to see its role.';
    note.textContent = defaultNote;
    egrlHost.appendChild(note);

    const setHot = (keys) => {
      svg.classList.toggle('has-hot', keys.length > 0);
      Object.entries(nodeEls).forEach(([id, el]) => el.classList.toggle('is-hot', keys.includes(id)));
      Object.entries(edgeEls).forEach(([id, el]) => el.classList.toggle('is-hot', keys.includes(id)));
    };
    const showNode = (id) => {
      const n = NODES[id];
      setHot([id, ...n.edges]);
      note.innerHTML = `<strong>${n.title.join(' ')}.</strong> ${n.desc}`;
    };
    const clear = () => { setHot([]); note.textContent = defaultNote; };
    Object.keys(nodeEls).forEach((id) => {
      const el = nodeEls[id];
      el.addEventListener('pointerenter', () => showNode(id));
      el.addEventListener('focus', () => showNode(id));
      el.addEventListener('click', () => showNode(id));
      el.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse' && document.activeElement !== el) clear(); });
      el.addEventListener('blur', clear);
    });
    document.querySelectorAll('#method .steps li[data-hl]').forEach((li) => {
      li.addEventListener('pointerenter', () => { li.classList.add('is-hot'); setHot(li.dataset.hl.split(' ')); });
      li.addEventListener('pointerleave', () => { li.classList.remove('is-hot'); setHot([]); });
    });

    if (!reduceMotion) {
      const ease = (p) => (p < 0.5 ? 2 * p * p : 1 - ((-2 * p + 2) ** 2) / 2);
      let running = false;
      let raf = 0;
      let start = 0;
      const ping = (id) => {
        const el = nodeEls[id];
        el.classList.remove('ping');
        void el.getBoundingClientRect();
        el.classList.add('ping');
      };
      const frame = (now) => {
        if (!start) start = now;
        const t = ((now - start) / 1000) % CYCLE;
        const live = {};
        packets.forEach((p) => {
          const on = t >= p.a && t <= p.b + 0.15;
          if (t < p.a) p.pinged = false;
          if (on) live[p.edge] = true;
          const k = ease(Math.min(1, Math.max(0, (t - p.a) / (p.b - p.a))));
          const pt = p.path.getPointAtLength(k * p.len);
          p.g.setAttribute('transform', `translate(${pt.x.toFixed(1)} ${pt.y.toFixed(1)})`);
          p.g.style.opacity = !on ? 0 : t > p.b ? 1 - (t - p.b) / 0.15 : Math.min(1, (t - p.a) / 0.08);
          if (t > p.b && on && !p.pinged) { p.pinged = true; ping(p.target); }
        });
        Object.entries(edgeEls).forEach(([id, el]) => el.classList.toggle('flow', !!live[id]));
        if (running) raf = requestAnimationFrame(frame);
      };
      const io = hasIO ? new IntersectionObserver(([entry]) => {
        if (entry.isIntersecting && !running) { running = true; raf = requestAnimationFrame(frame); }
        if (!entry.isIntersecting && running) { running = false; cancelAnimationFrame(raf); }
      }, { threshold: 0.2 }) : null;
      if (io) io.observe(svg); else { running = true; raf = requestAnimationFrame(frame); }
    }
  }

  // Non-reactive simulation: the logged expert and the ego rollout drive from S0 to S3 while neighbors replay their
  // logs. A snapshot is kept in each panel as the cars pass S0..S3, so the final frame matches the paper figure.
  const nrHost = document.getElementById('nrsim');
  if (nrHost) {
    const LANE = { top: 75, mid: 137, bot: 199 };
    const PANELS = [20, 460, 900, 1340];
    const ss = (a, b, t) => {
      const u = Math.min(1, Math.max(0, (t - a) / (b - a)));
      return u * u * (3 - 2 * u);
    };
    const expertAt = (t) => [160 + 467 * t, LANE.mid + (LANE.top - LANE.mid) * ss(1.15, 1.85, t)];
    const egoAt = (t) => [160 + 520 * t - 12 * t * t, LANE.mid + (LANE.bot - LANE.mid) * (ss(0.25, 0.85, t) - ss(2.15, 2.8, t))];
    // Each neighbor's x(t) is chosen so that no car straddles a panel border at t = 0..3 (the snapshot times)
    const NEIGHBORS = [
      (t) => [140 + 380 * t, LANE.top], (t) => [560 + 430 * t, LANE.mid],
      (t) => [-150 + 420 * t, LANE.mid], (t) => [300 + 475 * t, LANE.bot],
    ];
    const pose = (f, t) => {
      const [x, y] = f(t);
      const [x0, y0] = f(Math.max(0, t - 0.01));
      const [x1, y1] = f(Math.min(3, t + 0.01));
      return [x, y, (Math.atan2(y1 - y0, x1 - x0) * 180) / Math.PI];
    };
    const reward = (t) => {
      const [ex, ey] = expertAt(t);
      const [gx, gy] = egoAt(t);
      return Math.exp(-Math.hypot(ex - gx, ey - gy) / 110);
    };

    nrHost.innerHTML = '';
    const steps = document.createElement('div');
    steps.className = 'nr-steps';
    steps.setAttribute('aria-hidden', 'true');
    steps.innerHTML = PANELS.map((x, k) => `<span><i>S</i><sub>${k}</sub></span>`).join('');
    nrHost.appendChild(steps);
    const stepEls = Array.from(steps.children);
    const narrow = window.matchMedia('(max-width: 560px)');

    const svg = svgEl('svg', {
      viewBox: '0 0 1800 270', role: 'img',
      'aria-label': 'Animation of non-reactive simulation: the ego rollout drifts away from the logged expert and recovers, while neighbor vehicles replay their logs',
    }, nrHost);
    const defs = svgEl('defs', {}, svg);
    defs.innerHTML = '<marker id="nr-tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">'
      + '<path d="M0 0 L10 5 L0 10 z" fill="#f08a24"/></marker>'
      + PANELS.map((x, k) => `<clipPath id="nr-clip-${k}"><rect x="${x}" y="8" width="440" height="254"/></clipPath>`).join('');
    const road = svgEl('g', { class: 'nr-road' }, svg);
    PANELS.forEach((x) => svgEl('rect', { class: 'nr-panel', x, y: 8, width: 440, height: 254 }, road));
    [44, 230].forEach((y) => svgEl('line', { x1: 20, x2: 1780, y1: y, y2: y }, road));
    [106, 168].forEach((y) => svgEl('line', { class: 'dash', x1: 20, x2: 1780, y1: y, y2: y }, road));

    const car = (parent, cls) => {
      const g = svgEl('g', { class: `nr-car ${cls}` }, parent);
      svgEl('rect', { x: -38, y: -20, width: 76, height: 40, rx: 4 }, g);
      svgEl('path', { class: 'nose', d: 'M25 -10 L35 0 L25 10 Z' }, g);
      return g;
    };
    const place = (g, [x, y, a]) => g.setAttribute('transform', `translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${a.toFixed(2)})`);
    const arrow = (parent) => svgEl('line', { class: 'nr-gap', 'marker-start': 'url(#nr-tip)', 'marker-end': 'url(#nr-tip)' }, parent);
    const setArrow = (line, t) => {
      const [ex, ey] = expertAt(t);
      const [gx, gy] = egoAt(t);
      const show = Math.hypot(ex - gx, ey - gy) > 14;
      line.style.display = show ? '' : 'none';
      if (show) { line.setAttribute('x1', ex); line.setAttribute('y1', ey); line.setAttribute('x2', gx); line.setAttribute('y2', gy); }
    };

    const scene = svgEl('g', { class: 'nr-scene' }, svg);
    const ghosts = PANELS.map((x0, k) => {
      const g = svgEl('g', { class: 'nr-ghost', 'clip-path': `url(#nr-clip-${k})` }, scene);
      // A snapshot only keeps neighbors that lie fully inside its panel, so no car is cut in half by a border
      NEIGHBORS.forEach((f) => {
        const [x] = f(k);
        if (x - 38 >= x0 + 6 && x + 38 <= x0 + 434) place(car(g, 'nb'), pose(f, k));
      });
      place(car(g, 'ego'), pose(egoAt, k));
      place(car(g, 'expert'), pose(expertAt, k));
      setArrow(arrow(g), k);
      return g;
    });
    const live = svgEl('g', { class: 'nr-live' }, scene);
    const trailExpert = svgEl('path', { class: 'nr-trail expert' }, live);
    const trailEgo = svgEl('path', { class: 'nr-trail ego' }, live);
    const nbCars = NEIGHBORS.map(() => car(live, 'nb'));
    const egoCar = car(live, 'ego');
    const expertCar = car(live, 'expert');
    const gapLine = arrow(live);

    const bar = document.createElement('div');
    bar.className = 'nr-controls';
    bar.innerHTML = '<button type="button" class="nr-play" aria-label="Play animation"></button>'
      + '<input type="range" min="0" max="300" value="0" step="1" aria-label="Simulation time from S0 to S3">'
      + '<div class="nr-meter" aria-hidden="true"><span>Reward</span><i><b></b></i></div>';
    nrHost.appendChild(bar);
    const legend = document.createElement('div');
    legend.className = 'vlegend nr-legend';
    legend.innerHTML = '<span><i style="background:#0f9e94"></i>Logged expert</span><span><i style="background:#12344d"></i>Ego rollout</span>'
      + '<span><i style="background:#70777d"></i>Neighbor agents (log replay)</span><span><i style="background:#f08a24"></i>Expert&ndash;ego distance (reward)</span>';
    nrHost.appendChild(legend);
    const playBtn = bar.querySelector('.nr-play');
    const scrub = bar.querySelector('input');
    const meter = bar.querySelector('.nr-meter b');

    const trail = (f, t) => {
      let d = '';
      for (let s = 0; s <= t + 1e-9; s += 0.03) {
        const [x, y] = f(s);
        d += `${d ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`;
      }
      const [x, y] = f(t);
      return `${d}L${x.toFixed(1)} ${y.toFixed(1)}`;
    };
    const render = (t) => {
      // Narrow screens show half of the strip and pan with the cars; wide screens show all four panels.
      const viewW = narrow.matches ? 900 : 1800;
      const [ex0] = expertAt(t);
      const [gx0] = egoAt(t);
      const camX = Math.min(1800 - viewW, Math.max(0, (ex0 + gx0) / 2 - 380));
      svg.setAttribute('viewBox', `${camX.toFixed(1)} 0 ${viewW} 270`);
      stepEls.forEach((s, k) => {
        const left = ((PANELS[k] + 220 - camX) / viewW) * 100;
        s.style.left = `${left.toFixed(2)}%`;
        s.style.visibility = left < 4 || left > 96 ? 'hidden' : '';
      });
      NEIGHBORS.forEach((f, i) => place(nbCars[i], pose(f, t)));
      place(egoCar, pose(egoAt, t));
      place(expertCar, pose(expertAt, t));
      setArrow(gapLine, t);
      trailExpert.setAttribute('d', trail(expertAt, t));
      trailEgo.setAttribute('d', trail(egoAt, t));
      ghosts.forEach((g, k) => g.classList.toggle('on', t >= k - 1e-6));
      stepEls.forEach((s, k) => {
        s.classList.toggle('past', t >= k - 1e-6);
        s.classList.toggle('now', Math.abs(t - k) < 0.35);
      });
      const r = reward(t);
      meter.style.width = `${(r * 100).toFixed(1)}%`;
      meter.style.backgroundColor = `hsl(${Math.round(25 + r * 130)} 70% 45%)`;
      scrub.value = Math.round(t * 100);
    };

    let t = reduceMotion ? 3 : 0;
    let playing = false;
    let userPaused = reduceMotion;
    let visible = false;
    let raf = 0;
    let last = 0;
    let hold = 0;
    const SPEED = 3 / 7.5;
    const setBtn = () => {
      playBtn.classList.toggle('is-playing', playing);
      playBtn.setAttribute('aria-label', playing ? 'Pause animation' : 'Play animation');
    };
    const tick = (now) => {
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
      last = now;
      if (t >= 3) {
        hold += dt;
        scene.style.opacity = hold > 2 ? Math.max(0, 1 - (hold - 2) / 0.5) : 1;
        if (hold > 2.5) {
          t = 0;
          hold = 0;
          scene.style.opacity = 1;
        }
      } else {
        t = Math.min(3, t + dt * SPEED);
      }
      render(t);
      if (playing) raf = requestAnimationFrame(tick);
    };
    const play = () => {
      if (playing) return;
      if (t >= 3) { t = 0; hold = 0; }
      playing = true;
      last = 0;
      setBtn();
      raf = requestAnimationFrame(tick);
    };
    const pause = () => {
      playing = false;
      cancelAnimationFrame(raf);
      scene.style.opacity = 1;
      setBtn();
    };
    playBtn.addEventListener('click', () => {
      if (playing) { userPaused = true; pause(); } else { userPaused = false; play(); }
    });
    scrub.addEventListener('input', () => {
      userPaused = true;
      pause();
      hold = 0;
      t = Number(scrub.value) / 100;
      render(t);
    });
    render(t);
    setBtn();
    narrow.addEventListener('change', () => render(t));
    if (hasIO) {
      new IntersectionObserver(([entry]) => {
        visible = entry.isIntersecting;
        if (visible && !userPaused) play();
        if (!visible && playing) pause();
      }, { threshold: 0.4 }).observe(svg);
    }
  }

  // Policy network: packets flow from every input through its encoders into the concat bar, the joint MLP and the
  // policy head, whose Gaussians sample a new action each cycle.
  const anHost = document.getElementById('archnet');
  if (anHost) {
    const grid = anHost.querySelector('.an-grid');
    const cat = grid.querySelector('.an-cat');
    const joint = grid.querySelector('.an-joint');
    const head = grid.querySelector('.an-head');
    const ROWS = ['ego', 'lanes', 'route', 'agents', 'static'];
    const CYCLE = 6.2;
    const SEG_OFF = 5.6;
    // Per wire: [start s, travel s, dots, dot radius, stagger s]. Many point packets become a few lane tokens,
    // then a single vector per input.
    const ROW_SPEC = {
      ego: [[0.35, 0.85, 1, 4, 0]],
      lanes: [[0, 0.5, 5, 2.3, 0.05], [0.8, 0.45, 3, 3.3, 0.07]],
      route: [[0, 0.5, 5, 2.3, 0.05], [0.8, 0.45, 3, 3.3, 0.07]],
      agents: [[0.35, 0.85, 4, 3, 0.07]],
      static: [[0.35, 0.85, 3, 3, 0.07]],
    };
    const svg = svgEl('svg', { class: 'an-wires', 'aria-hidden': 'true' });
    grid.prepend(svg);
    const wires = [];
    const addWire = (from, to, k, [a, dur, n, rad, gap]) => {
      wires.push({ from, to, k, a, dur, n, rad, gap, path: svgEl('path', { class: 'an-wire', 'data-k': k }, svg) });
    };
    ROWS.forEach((k, r) => {
      const chain = ['.an-in', '.an-pl', '.an-set'].map((c) => grid.querySelector(`${c}[data-k="${k}"]`)).filter(Boolean);
      chain.push(cat.querySelector(`[data-k="${k}"]`));
      const spec = [...ROW_SPEC[k], [1.45, 0.45, 1, 5, 0]].map(([a, ...rest]) => [a + r * 0.09, ...rest]);
      for (let i = 0; i < chain.length - 1; i += 1) addWire(chain[i], chain[i + 1], k, spec[i]);
    });
    addWire(cat, joint, 'joint', [2.35, 0.45, 1, 5.5, 0]);
    addWire(joint, head, 'head', [2.9, 0.45, 1, 5.5, 0]);
    wires.forEach((w) => {
      w.dots = Array.from({ length: w.n }, () => svgEl('circle', { class: 'an-dot', r: w.rad, 'fill-opacity': 0, 'data-k': w.k }, svg));
      w.end = w.a + (w.n - 1) * w.gap + w.dur;
    });

    const layout = () => {
      const g = grid.getBoundingClientRect();
      svg.setAttribute('viewBox', `0 0 ${g.width.toFixed(1)} ${g.height.toFixed(1)}`);
      wires.forEach((w) => {
        const a = w.from.getBoundingClientRect();
        const b = w.to.getBoundingClientRect();
        let p;
        if (b.left >= a.right - 1) {
          p = [a.right, a.top + a.height / 2, b.left, b.top + b.height / 2];
          const m = (p[2] - p[0]) / 2;
          p = [p[0], p[1], p[0] + m, p[1], p[2] - m, p[3], p[2], p[3]];
        } else {
          p = [a.left + a.width / 2, a.bottom, b.left + b.width / 2, b.top];
          const m = (p[3] - p[1]) / 2;
          p = [p[0], p[1], p[0], p[1] + m, p[2], p[3] - m, p[2], p[3]];
        }
        const c = p.map((v, i) => (v - (i % 2 ? g.top : g.left)).toFixed(1));
        w.path.setAttribute('d', `M${c[0]} ${c[1]} C${c[2]} ${c[3]} ${c[4]} ${c[5]} ${c[6]} ${c[7]}`);
        w.len = w.path.getTotalLength();
      });
    };

    // Policy head: Gaussians over normalized steering and acceleration, with the sampled action in physical units
    const sgn = (v, d) => `${v < 0 ? '\u2212' : '+'}${Math.abs(v).toFixed(d)}`;
    const DISTS = [
      { label: 'Steering', fmt: (v) => `${sgn(v * 48, 1)}\u00b0` },
      { label: 'Accel.', fmt: (v) => `${sgn(v * (v >= 0 ? 2.4 : 3.2), 2)} m/s\u00b2` },
    ];
    // [mean, std, z] for steering, then acceleration; sample = mean + std * z
    const SCEN = [
      [[0.03, 0.07, 0.5], [0.32, 0.12, -0.4]],
      [[-0.21, 0.09, 0.3], [0.08, 0.1, 0.6]],
      [[0.27, 0.08, -0.5], [-0.38, 0.13, 0.2]],
      [[-0.02, 0.06, -0.8], [-0.12, 0.09, -0.5]],
      [[0.11, 0.07, 0.2], [0.46, 0.14, 0.3]],
    ];
    const X = (v) => 6 + ((v + 1) / 2) * 108;
    const distEls = DISTS.map((d) => {
      const row = document.createElement('div');
      row.className = 'an-dist';
      row.innerHTML = `<span>${d.label}</span>`;
      const s = svgEl('svg', { viewBox: '0 0 120 36', 'aria-hidden': 'true' }, row);
      const fill = svgEl('path', { class: 'an-g-fill' }, s);
      const line = svgEl('path', { class: 'an-g-line' }, s);
      svgEl('line', { class: 'an-g-axis', x1: 6, x2: 114, y1: 26, y2: 26 }, s);
      [-1, 0, 1].forEach((v) => {
        svgEl('text', { class: 'an-g-tick', x: X(v), y: 35.5, 'text-anchor': 'middle' }, s).textContent = v < 0 ? '\u22121' : String(v);
      });
      const smp = svgEl('g', { class: 'an-smp' }, s);
      svgEl('line', { x1: 0, x2: 0, y1: 26, y2: 2 }, smp);
      svgEl('circle', { cx: 0, cy: 26, r: 2.6 }, smp);
      const out = document.createElement('output');
      row.appendChild(out);
      head.querySelector('.an-dists').appendChild(row);
      return { d, fill, line, smp, out };
    });
    const drawDists = (from, to, m) => {
      distEls.forEach((de, i) => {
        const mu = from[i][0] + (to[i][0] - from[i][0]) * m;
        const sd = from[i][1] + (to[i][1] - from[i][1]) * m;
        let d = '';
        for (let j = 0; j <= 120; j += 1) {
          const v = -1 + j / 60;
          d += `${j ? 'L' : 'M'}${X(v).toFixed(1)} ${(26 - 22 * Math.exp(-0.5 * ((v - mu) / sd) ** 2)).toFixed(1)}`;
        }
        de.line.setAttribute('d', d);
        de.fill.setAttribute('d', `${d}L114 26L6 26Z`);
      });
    };
    const showSample = (sc) => {
      distEls.forEach((de, i) => {
        const v = Math.max(-1, Math.min(1, sc[i][0] + sc[i][1] * sc[i][2]));
        de.smp.style.transform = `translate(${X(v).toFixed(1)}px, 0)`;
        de.out.textContent = de.d.fmt(v);
      });
    };

    layout();
    if (window.ResizeObserver) new ResizeObserver(layout).observe(grid);
    else window.addEventListener('resize', layout);
    if (document.fonts) document.fonts.ready.then(layout);

    const segs = Array.from(cat.children);
    if (reduceMotion) {
      segs.forEach((s) => s.classList.add('on'));
      drawDists(SCEN[0], SCEN[0], 1);
      showSample(SCEN[0]);
    } else {
      const ease = (p) => (p < 0.5 ? 2 * p * p : 1 - ((-2 * p + 2) ** 2) / 2);
      const segWire = {};
      wires.forEach((w) => { if (w.to.parentNode === cat) segWire[w.k] = w; });
      const ping = (el) => {
        el.classList.remove('ping');
        void el.getBoundingClientRect();
        el.classList.add('ping');
      };
      const pick = (i) => SCEN[((i % SCEN.length) + SCEN.length) % SCEN.length];
      drawDists(pick(-1), pick(-1), 1);
      showSample(pick(-1));
      let running = false;
      let raf = 0;
      let base = 0;
      let startAt = 0;
      let lastCycle = -1;
      let lastT = 0;
      let lastM = -1;
      let sampled = -1;
      let elapsed = 0;
      const frame = (now) => {
        if (!startAt) startAt = now;
        elapsed = base + (now - startAt) / 1000;
        const ci = Math.floor(elapsed / CYCLE);
        const t = elapsed - ci * CYCLE;
        if (ci !== lastCycle) { lastCycle = ci; lastT = t; }
        wires.forEach((w) => {
          let live = false;
          w.dots.forEach((dot, i) => {
            const p = (t - w.a - i * w.gap) / w.dur;
            if (p < 0 || p > 1.25) { dot.setAttribute('fill-opacity', 0); return; }
            live = true;
            const pt = w.path.getPointAtLength(ease(Math.min(1, p)) * w.len);
            dot.setAttribute('cx', pt.x.toFixed(1));
            dot.setAttribute('cy', pt.y.toFixed(1));
            dot.setAttribute('fill-opacity', (p > 1 ? (1.25 - p) * 4 : Math.min(1, p * 8)).toFixed(2));
          });
          if (live !== w.live) { w.live = live; w.path.classList.toggle('flow', live); }
          if (lastT < w.end && t >= w.end && w.to.parentNode !== cat) ping(w.to);
        });
        segs.forEach((s) => {
          const on = t >= segWire[s.dataset.k].end && t < SEG_OFF;
          if (on !== s.classList.contains('on')) s.classList.toggle('on', on);
        });
        const m = Math.max(0, Math.min(1, (t - 3.35) / 0.4));
        if (m !== lastM) { lastM = m; drawDists(pick(ci - 1), pick(ci), ease(m)); }
        const want = t >= 3.8 ? ci : ci - 1;
        if (want !== sampled) { sampled = want; showSample(pick(want)); }
        lastT = t;
        if (running) raf = requestAnimationFrame(frame);
      };
      const play = () => { if (!running) { running = true; startAt = 0; raf = requestAnimationFrame(frame); } };
      const stop = () => { if (running) { running = false; cancelAnimationFrame(raf); base = elapsed; } };
      if (hasIO) {
        new IntersectionObserver(([entry]) => { if (entry.isIntersecting) play(); else stop(); }, { threshold: 0.25 }).observe(grid);
      } else play();
    }
  }

  // Looping clips: play only while visible; reduced-motion users get a paused video
  if (hasIO && !reduceMotion) {
    const vio = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        const video = entry.target;
        if (entry.isIntersecting) video.play().catch(() => {});
        else video.pause();
      });
    }, { threshold: 0.35 });
    document.querySelectorAll('video[data-loop]').forEach((video) => vio.observe(video));
  }

  // Highlight the current section in the nav
  const links = Array.from(document.querySelectorAll('.navlinks a'));
  const targets = links.map((a) => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  if (hasIO && targets.length) {
    const nio = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        links.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === `#${entry.target.id}`));
      });
    }, { rootMargin: '-40% 0px -55% 0px' });
    targets.forEach((t) => nio.observe(t));
  }

  // Copy BibTeX
  const copyBtn = document.getElementById('copy-bib');
  const bib = document.getElementById('bibtex-code');
  const copyStatus = document.getElementById('copy-status');
  if (copyBtn && bib && copyStatus) {
    let resetCopy;
    copyBtn.addEventListener('click', async () => {
      clearTimeout(resetCopy);
      let copied = false;
      try {
        await navigator.clipboard.writeText(bib.innerText.trim());
        copied = true;
      } catch {
        const range = document.createRange();
        range.selectNodeContents(bib);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        try {
          copied = document.execCommand('copy');
        } catch (err) {
          console.warn('BibTeX clipboard fallback failed:', err);
        }
        if (copied) sel.removeAllRanges();
      }
      copyStatus.classList.toggle('sr-only', copied);
      if (!copied) {
        copyBtn.textContent = 'Copy';
        copyStatus.textContent = 'Could not copy automatically. Copy the selected citation manually.';
        return;
      }
      copyStatus.textContent = 'BibTeX copied to the clipboard.';
      copyBtn.textContent = 'Copied!';
      resetCopy = setTimeout(() => {
        copyBtn.textContent = 'Copy';
        copyStatus.textContent = '';
      }, 1800);
    });
    copyBtn.hidden = false;
  }
})();
