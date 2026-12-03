/* ReLimb interactive page: loading, simulation driver (Web Worker with main-thread fallback), three.js rendering, controls. */
{
  'use strict';
  const $ = (id) => document.getElementById(id);
  const LEGS = ['FL', 'FR', 'RL', 'RR'];
  const PARTS = ['thigh', 'calf', 'steer', 'wheel'];
  const LEG_NAME = { FL: 'front-left', FR: 'front-right', RL: 'rear-left', RR: 'rear-right' };
  const PART_NAME = { thigh: 'thigh', calf: 'calf', steer: 'steering', wheel: 'wheel' };
  const TRUNC_NAME = { 1: 'wheel removed', 2: 'wheel and steering removed', 3: 'calf and below removed', 4: 'whole leg removed' };
  const DT = 0.02, MAX_STEPS_PER_FRAME = 8, VX_DEADZONE = 0.1;
  const MOTOR_COL = ['var(--ok)', 'var(--warn)', 'var(--hold)', 'transparent'];
  const MOTOR_HEX = ['#2f9e64', '#d9a21b', '#8061c9', 'transparent'];

  // ------------------------------------------------------------------ fault text helpers
  function describe(item) {
    const c = item.indexOf(':'); if (c < 0) return item;
    const kind = item.slice(0, c), tg = item.slice(c + 1);
    const partsTxt = (ps) => ps.length === 4 ? 'whole leg' : ps.map((p) => PART_NAME[p] || p).join(' + ');
    if (kind === 'trunc') return tg.split(',').map((pr) => { const [l, n] = pr.split('='); return (l === 'ALL' ? 'all legs' : LEG_NAME[l] || l) + ': ' + (TRUNC_NAME[n] || n); }).join('; ');
    if (kind === 'limp' || kind === 'unpower') {
      const what = kind === 'limp' ? 'no torque, feedback kept' : 'unpowered, feedback lost';
      if (tg.includes('.')) { const [l, ps] = tg.split('.'); return `${LEG_NAME[l] || l} ${partsTxt(ps.split('+'))}: ${what}`; }
      return tg.split('+').map((l) => LEG_NAME[l] || l).join(' + ') + ` leg${tg.includes('+') ? 's' : ''}: ${what}`;
    }
    if (kind === 'cut') { const m = tg.match(/^(\w+)\.(\w+)@?([\d.]*)$/); if (m) return `${LEG_NAME[m[1]] || m[1]} ${m[2]} cut, ${Math.round(100 * (+m[3] || 0.55))}% kept`; }
    if (kind === 'outage') return tg.replace('.', ' ') + ' (feedback outage)';
    return item;
  }

  // ------------------------------------------------------------------ loading
  const RT_KEY = 0x5EB1A7C3;
  function unpackRT(buf) {
    const u = new Uint8Array(buf.slice(0)); let s = RT_KEY >>> 0;
    for (let i = 0; i < u.length; i++) { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; u[i] ^= s & 255; }
    const td = new TextDecoder(), dv = new DataView(u.buffer);
    if (td.decode(u.subarray(0, 4)) !== 'RLM1') throw new Error('rt.dat: bad data');
    const nj = dv.getUint32(4, true), nx = dv.getUint32(8 + nj, true), o = 12 + nj + nx;
    return { pman: JSON.parse(td.decode(u.subarray(8, 8 + nj))), xml: td.decode(u.subarray(12 + nj, o)), pbin: u.buffer.slice(o) };
  }

  async function fetchAll(list, onProgress) {
    const total = list.reduce((s, f) => s + (f[2] || 0), 0);
    let done = 0;
    const one = async ([url, kind, size]) => {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
      if (kind !== 'arraybuffer' || !r.body || !r.body.getReader) {
        const v = kind === 'json' ? await r.json() : kind === 'text' ? await r.text() : await r.arrayBuffer();
        done += size || 0; onProgress(done / total); return v;
      }
      const reader = r.body.getReader(), chunks = []; let n = 0;
      for (;;) { const { done: fin, value } = await reader.read(); if (fin) break; chunks.push(value); n += value.length; done += value.length; onProgress(Math.min(done / total, 1)); }
      const out = new Uint8Array(n); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
      return out.buffer;
    };
    return Promise.all(list.map(one));
  }

  function loadScript(src) {
    return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('cannot load ' + src)); document.head.appendChild(s); });
  }

  /** RPC to the simulation host: Web Worker first, main thread if workers are unavailable. */
  async function startHost(init) {
    const viaWorker = () => new Promise((resolve, reject) => {
      let w;
      try { w = new Worker('sim_worker.js'); } catch (e) { reject(e); return; }
      const pend = new Map(); let seq = 0;
      const timer = setTimeout(() => { w.terminate(); reject(new Error('worker start timeout')); }, 30000);
      w.onmessage = (ev) => { const { id, ok, result, error } = ev.data; const p = pend.get(id); if (!p) return; pend.delete(id); ok ? p.res(result) : p.rej(new Error(error)); };
      w.onerror = (ev) => { clearTimeout(timer); w.terminate(); reject(new Error(ev.message || 'worker error')); };
      const call = (op, args, transfer) => new Promise((res, rej) => { const id = ++seq; pend.set(id, { res, rej }); w.postMessage({ id, op, args }, transfer || []); });
      const wasm = init.wasm.slice(0), policyBin = init.policyBin.slice(0);   // copies: the originals stay for the main-thread fallback
      call('init', Object.assign({}, init, { wasm, policyBin }), [wasm, policyBin]).then((info) => { clearTimeout(timer); resolve({ call, info, mode: 'worker' }); }, (e) => { clearTimeout(timer); w.terminate(); reject(e); });
    });
    try { return await viaWorker(); } catch (e) {
      console.warn('Web Worker unavailable, running on the main thread:', e);
      await loadScript('vendor/mujoco_classic.js'); await loadScript('relimb_core.js'); await loadScript('sim_host.js');
      const host = await window.ReLimbHost.Host.create(init);
      const call = (op, args) => new Promise((res, rej) => { try {
        const f = { reset: 'reset', fault: 'fault', schedule: 'setSchedule', options: 'setOptions', advance: 'advance' }[op];
        res(host[f](args));
      } catch (err) { rej(err); } });
      return { call, info: host.info(), mode: 'main thread' };
    }
  }

  // ------------------------------------------------------------------ three.js scene
  const THREE = window.THREE;
  (THREE.Object3D.DEFAULT_UP || THREE.Object3D.DefaultUp).set(0, 0, 1);
  const canvas = $('cv'), view = $('view');
  const REF = /[?&]ref\b/.test(location.search);               // reference-view mode (side-by-side with MuJoCo renders)
  const QS = new URLSearchParams(location.search);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance', preserveDrawingBuffer: REF });
  renderer.setPixelRatio(REF ? 1 : Math.min(window.devicePixelRatio || 1, 2));
  // MuJoCo look: linear output (no sRGB / tone mapping), Phong-type materials, headlight + the model's overhead light with shadows
  renderer.outputEncoding = THREE.LinearEncoding;
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0, 0, 0);                    // MuJoCo: no skybox -> black
  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 120);   // MuJoCo default fovy 45
  camera.up.set(0, 0, 1);
  const rgb = (r, g, b) => new THREE.Color().setRGB(r, g, b);
  // vis.headlight defaults: ambient 0.1, diffuse 0.4, specular 0.5 (headlight follows the camera)
  scene.add(new THREE.AmbientLight(0xffffff, 0.1));
  const headlight = new THREE.DirectionalLight(0xffffff, 0.4); scene.add(headlight); scene.add(headlight.target);
  // scene light of the model: <light pos="0 0 2" dir="0 0 -1" directional="true"/> (diffuse 0.7, specular 0.3, casts shadows)
  const sun = new THREE.DirectionalLight(0xffffff, 0.7);
  sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
  const SH = 1.6;
  Object.assign(sun.shadow.camera, { left: -SH, right: SH, top: SH, bottom: -SH, near: 0.1, far: 6 });
  sun.shadow.camera.up.set(0, 1, 0);                              // straight-down light: keep the shadow camera's up off the view axis
  sun.shadow.bias = -0.0003; sun.shadow.normalBias = 0.004; sun.shadow.radius = 2;
  scene.add(sun); scene.add(sun.target);

  function checkerTexture() {   // = <texture builtin="checker" rgb1="0.34 0.38 0.44" rgb2="0.24 0.27 0.32" width="512" height="512"/>
    const c = document.createElement('canvas'); c.width = c.height = 512; const g = c.getContext('2d');
    const c1 = 'rgb(' + [0.34, 0.38, 0.44].map((v) => Math.round(v * 255)).join(',') + ')', c2 = 'rgb(' + [0.24, 0.27, 0.32].map((v) => Math.round(v * 255)).join(',') + ')';
    g.fillStyle = c1; g.fillRect(0, 0, 512, 512); g.fillStyle = c2; g.fillRect(256, 0, 256, 256); g.fillRect(0, 256, 256, 256);
    const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = Math.min(16, renderer.capabilities.getMaxAnisotropy());
    return t;
  }
  const GROUND = 120;
  const groundTex = checkerTexture(); groundTex.repeat.set(GROUND, GROUND);   // matches the MuJoCo render of this floor: 0.5 m squares
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(GROUND, GROUND),
    new THREE.MeshPhongMaterial({ map: groundTex, specular: rgb(0.3, 0.3, 0.3), shininess: 64 }));
  ground.receiveShadow = true; scene.add(ground);

  // path trail of the base on the ground
  const TRAIL_N = 3000;
  const trailPos = new Float32Array(TRAIL_N * 3);
  const trailGeo = new THREE.BufferGeometry(); trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPos, 3)); trailGeo.setDrawRange(0, 0);
  const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0xe8622c, transparent: true, opacity: 0.8 }));
  trail.frustumCulled = false; trail.visible = !REF; scene.add(trail);
  let trailN = 0;
  function trailReset() { trailN = 0; trailGeo.setDrawRange(0, 0); }
  function trailPush(x, y) {
    if (trailN > 0) { const i = (trailN - 1) * 3; if (Math.hypot(x - trailPos[i], y - trailPos[i + 1]) < 0.01) return; }
    if (trailN >= TRAIL_N) { trailPos.copyWithin(0, 3); trailN--; }
    trailPos[trailN * 3] = x; trailPos[trailN * 3 + 1] = y; trailPos[trailN * 3 + 2] = 0.002; trailN++;
    trailGeo.attributes.position.needsUpdate = true; trailGeo.setDrawRange(0, trailN);
  }

  // part colours of the local sim2sim (sim_core._add_mesh_visuals) with MuJoCo's default material (specular 0.5, shininess 0.5)
  const phong = (r, g, b) => new THREE.MeshPhongMaterial({ color: rgb(r, g, b), specular: rgb(0.3, 0.3, 0.3), shininess: 64 });   // light specular 0.3-0.5 folded in
  const MAT = {
    base: phong(0.18, 0.30, 0.52), thigh: phong(0.80, 0.80, 0.82), calf: phong(0.62, 0.66, 0.72), steer: phong(0.32, 0.32, 0.34),
    wheel: phong(0.08, 0.08, 0.08), stub: phong(0.85, 0.35, 0.10),
  };

  function buildMeshes(man, buf) {
    const out = {};
    for (const e of man.meshes) {
      const q = new Uint16Array(buf, e.pos[0], e.pos[1] / 2);
      const pos = new Float32Array(q.length);
      for (let i = 0; i < q.length; i++) { const k = i % 3; pos[i] = e.lo[k] + (q[i] / 65535) * (e.hi[k] - e.lo[k]); }
      const nrm = new Int8Array(buf, e.nrm[0], e.nrm[1]);
      const idx = e.index_type === 'u16' ? new Uint16Array(buf, e.idx[0], e.idx[1] / 2) : new Uint32Array(buf, e.idx[0], e.idx[1] / 4);
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3, true));
      g.setIndex(new THREE.BufferAttribute(idx, 1));
      g.computeBoundingSphere();
      out[e.body] = g;
    }
    return out;
  }

  const robot = { groups: [], meshObj: {}, stubObj: {}, stubInfo: {}, partOfBody: {}, base: 1 };
  function buildRobot(info, geoms) {
    info.bodyNames.forEach((name, b) => {
      const grp = new THREE.Group(); scene.add(grp); robot.groups[b] = grp;
      if (b === 0) return;
      const part = PARTS.find((p) => name.includes(p)) || 'base';
      if (geoms[name]) {
        const mesh = new THREE.Mesh(geoms[name], MAT[part]); mesh.castShadow = true; mesh.receiveShadow = true;
        grp.add(mesh); robot.meshObj[b] = mesh;
      }
    });
    robot.base = info.base;
    for (const [k, b] of Object.entries(info.bodies)) robot.partOfBody[k] = b;
    for (const [k, s] of Object.entries(info.stubs)) {
      robot.stubInfo[k] = s;
      const holder = new THREE.Group();
      holder.position.set(s.pos[0], s.pos[1], s.pos[2]);
      holder.quaternion.set(s.quat[1], s.quat[2], s.quat[3], s.quat[0]);
      holder.visible = false; robot.groups[s.body].add(holder); robot.stubObj[k] = holder;
    }
  }
  function stubGeometry(s, size) {
    if (s.type === 'box') return new THREE.BoxGeometry(2 * size[0], 2 * size[1], 2 * size[2]);
    const g = new THREE.CapsuleGeometry(size[0], 2 * size[1], 6, 14); g.rotateX(Math.PI / 2); return g;   // MuJoCo capsule axis = local z
  }

  // ------------------------------------------------------------------ camera (MuJoCo free-camera convention, sim_node default view)
  // azimuth / elevation in degrees as in MuJoCo (sim_node cam_params: distance 2.0, azimuth 135, elevation -20); the look-at point
  // follows the base like sim_node's _aim, through a short exponential filter (time constant TAU) so small body motions do not shake
  // the view.  Chase mode measures the azimuth from the robot's heading instead of the world x axis.
  const CAM0 = { az: 135, el: -20, dist: 2.0 };
  const cam = { az: CAM0.az, el: CAM0.el, dist: CAM0.dist, chase: false, target: new THREE.Vector3(0, 0, 0.27), heading: 0, TAU: 0.12 };
  const camDir = new THREE.Vector3();
  function placeCamera() {
    const az = (cam.chase ? cam.heading * 180 / Math.PI : 0) + cam.az;
    const a = az * Math.PI / 180, e = cam.el * Math.PI / 180;
    const dist = REF ? cam.dist : cam.dist * Math.sqrt(Math.max(1, 1.2 / Math.max(camera.aspect, 0.3)));   // portrait screens: step back
    camDir.set(Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e));     // MuJoCo forward vector
    camera.position.copy(cam.target).addScaledVector(camDir, -dist);
    camera.lookAt(cam.target);
    headlight.position.copy(camera.position); headlight.target.position.copy(cam.target);
    // overhead light: shadow frustum follows the robot, snapped to whole shadow-map texels (no shimmering edges)
    const texel = (2 * SH) / sun.shadow.mapSize.x;
    const sx = Math.round(cam.target.x / texel) * texel, sy = Math.round(cam.target.y / texel) * texel;
    sun.position.set(sx, sy, 3.0); sun.target.position.set(sx, sy, 0);
    ground.position.set(Math.round(cam.target.x), Math.round(cam.target.y), 0);
  }
  { // pointer orbit / zoom (drag: azimuth / elevation; wheel or pinch: distance)
    const ptrs = new Map(); let pinch0 = 0, dist0 = 0;
    canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]); if (ptrs.size === 2) { const [p, q] = [...ptrs.values()]; pinch0 = Math.hypot(p[0] - q[0], p[1] - q[1]); dist0 = cam.dist; } });
    canvas.addEventListener('pointermove', (e) => {
      if (!ptrs.has(e.pointerId)) return;
      const prev = ptrs.get(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]);
      if (ptrs.size === 1) { cam.az -= (e.clientX - prev[0]) * 0.35; cam.el = Math.min(-2, Math.max(-85, cam.el - (e.clientY - prev[1]) * 0.3)); }
      else if (ptrs.size === 2 && pinch0 > 0) { const [p, q] = [...ptrs.values()]; const d = Math.hypot(p[0] - q[0], p[1] - q[1]); cam.dist = Math.min(8, Math.max(0.6, dist0 * pinch0 / Math.max(d, 1))); }
    });
    const up = (e) => { ptrs.delete(e.pointerId); pinch0 = 0; };
    canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up);
    canvas.addEventListener('wheel', (e) => { e.preventDefault(); cam.dist = Math.min(8, Math.max(0.6, cam.dist * Math.exp(e.deltaY * 0.0012))); }, { passive: false });
    canvas.addEventListener('dblclick', () => { cam.az = cam.chase ? 0 : CAM0.az; cam.el = CAM0.el; cam.dist = CAM0.dist; });
  }
  function resize() {
    const w = view.clientWidth, h = view.clientHeight;
    renderer.setSize(w, h, false); camera.aspect = w / Math.max(h, 1); camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(view);

  // ------------------------------------------------------------------ motor maps (panel picker + HUD mini map)
  const SVGNS = 'http://www.w3.org/2000/svg';
  const el = (t, a = {}, kids = []) => { const e = document.createElementNS(SVGNS, t); for (const k in a) e.setAttribute(k, a[k]); kids.forEach((c) => e.appendChild(c)); return e; };
  const sel = new Set();
  const motorDots = { big: {}, mini: {} };
  function drawPicker() {
    const s = $('legsvg'); s.textContent = '';
    s.appendChild(el('rect', { x: 120, y: 62, width: 90, height: 126, rx: 12, fill: 'var(--soft)', stroke: 'var(--line)' }));
    s.appendChild(el('path', { d: 'M150 76 L165 64 L180 76', fill: 'none', stroke: 'var(--dim)', 'stroke-width': 2 }));
    const tx = el('text', { x: 165, y: 132, 'text-anchor': 'middle' }); tx.textContent = 'front ↑'; s.appendChild(tx);
    const POS = { FL: [4, 6], FR: [214, 6], RL: [4, 130], RR: [214, 130] };
    for (const l of LEGS) {
      const [x, y] = POS[l];
      const g = el('g', { class: 'leg' + (sel.has(l) ? ' sel' : ''), tabindex: 0, role: 'button', 'aria-pressed': sel.has(l), 'aria-label': LEG_NAME[l] + ' leg' });
      g.appendChild(el('rect', { class: 'frame', x, y, width: 112, height: 114, rx: 10 }));
      const t = el('text', { x: x + 56, y: y + 18, 'text-anchor': 'middle' }); t.textContent = LEG_NAME[l]; g.appendChild(t);
      PARTS.forEach((p, i) => {
        const cx = x + 16 + (i % 2) * 48, cy = y + 46 + Math.floor(i / 2) * 34;
        const c = el('circle', { cx, cy, r: 8, fill: MOTOR_COL[0], stroke: 'none', 'stroke-width': 3 });
        const tt = el('title'); tt.textContent = `${LEG_NAME[l]} ${PART_NAME[p]}`; c.appendChild(tt);
        g.appendChild(c); motorDots.big[l + '_' + p] = c;
        const lab = el('text', { x: cx + 11, y: cy + 4, style: 'font-size:11px' }); lab.textContent = p; g.appendChild(lab);
      });
      const toggle = () => { sel.has(l) ? sel.delete(l) : sel.add(l); drawPicker(); build(); refreshMotors(); };
      g.addEventListener('click', toggle);
      g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
      s.appendChild(g);
    }
    if (lastSnap) refreshMotors();
  }
  function drawMini() {
    const s = $('mini'); s.textContent = '';
    s.appendChild(el('rect', { x: 34, y: 22, width: 24, height: 48, rx: 5, fill: 'rgba(255,255,255,.16)' }));
    const POS = { FL: [4, 6], FR: [62, 6], RL: [4, 62], RR: [62, 62] };
    for (const l of LEGS) {
      const [x, y] = POS[l];
      PARTS.forEach((p, i) => {
        const c = el('circle', { cx: x + 6 + (i % 2) * 13, cy: y + 5 + Math.floor(i / 2) * 13, r: 5, fill: MOTOR_HEX[0], stroke: 'none', 'stroke-width': 2 });
        s.appendChild(c); motorDots.mini[l + '_' + p] = c;
      });
    }
  }
  function refreshMotors() {
    if (!lastSnap) return;
    const J = hostInfo.joints;
    J.forEach((j, i) => {
      const st = lastSnap.motor[i], on = lastSnap.online[i];
      for (const [key, set] of [['big', motorDots.big], ['mini', motorDots.mini]]) {
        const c = set[j]; if (!c) continue;
        c.setAttribute('fill', key === 'big' ? MOTOR_COL[st] : MOTOR_HEX[st]);
        const stroke = st === 3 ? (key === 'big' ? 'var(--rem)' : '#7b8792') : on ? 'none' : '#d64545';
        c.setAttribute('stroke', stroke);
      }
    });
  }

  // ------------------------------------------------------------------ fault builder
  const TYPES = { remove: 'Remove', limp: 'No torque', unpower: 'Unpower', cut: 'Cut' };
  let ftype = 'remove';
  const opt = { level: 3, parts: new Set(['thigh', 'calf', 'steer', 'wheel']), cutPart: 'calf', frac: 0.55 };
  function seg(name, items, cur, onPick) {
    const d = document.createElement('div'); d.className = 'seg'; d.setAttribute('role', 'radiogroup'); d.setAttribute('aria-label', name);
    for (const [v, label] of items) {
      const b = document.createElement('button'); b.type = 'button'; b.textContent = label; b.className = v === cur ? 'on' : '';
      b.setAttribute('aria-pressed', v === cur); b.addEventListener('click', () => onPick(v)); d.appendChild(b);
    }
    return d;
  }
  function drawType() {
    const t = $('ftype'); t.textContent = '';
    for (const [k, v] of Object.entries(TYPES)) {
      const b = document.createElement('button'); b.type = 'button'; b.textContent = v; b.className = k === ftype ? 'on' : ''; b.setAttribute('role', 'tab'); b.setAttribute('aria-selected', k === ftype);
      b.addEventListener('click', () => { ftype = k; drawType(); build(); }); t.appendChild(b);
    }
    const o = $('fopts'); o.textContent = '';
    if (ftype === 'remove') {
      o.appendChild(seg('what to remove', [[1, 'Wheel'], [2, 'Wheel + steering'], [3, 'Calf and below'], [4, 'Whole leg']], opt.level, (v) => { opt.level = v; drawType(); build(); }));
    } else if (ftype === 'limp' || ftype === 'unpower') {
      const items = [['all', 'Whole leg'], ...PARTS.map((p) => [p, PART_NAME[p]])];
      const d = document.createElement('div'); d.className = 'seg';
      for (const [v, label] of items) {
        const on = v === 'all' ? opt.parts.size === 4 : opt.parts.has(v) && opt.parts.size < 4;
        const b = document.createElement('button'); b.type = 'button'; b.textContent = label; b.className = on ? 'on' : ''; b.setAttribute('aria-pressed', on);
        b.addEventListener('click', () => {
          if (v === 'all') opt.parts = new Set(PARTS);
          else { if (opt.parts.size === 4) opt.parts = new Set(); opt.parts.has(v) ? opt.parts.delete(v) : opt.parts.add(v); if (!opt.parts.size) opt.parts = new Set(PARTS); }
          drawType(); build();
        });
        d.appendChild(b);
      }
      o.appendChild(d);
    } else if (ftype === 'cut') {
      o.appendChild(seg('segment', [['calf', 'Calf'], ['thigh', 'Thigh']], opt.cutPart, (v) => { opt.cutPart = v; drawType(); build(); }));
      const lab = document.createElement('label'); lab.className = 'sl';
      lab.innerHTML = '<span>kept</span><input type="range" min="0.2" max="1" step="0.05"><output></output>';
      const r = lab.querySelector('input'), out = lab.querySelector('output');
      r.value = opt.frac; out.textContent = Math.round(opt.frac * 100) + '%';
      r.addEventListener('input', () => { opt.frac = +r.value; out.textContent = Math.round(opt.frac * 100) + '%'; build(); });
      o.appendChild(lab);
    }
    const hints = { remove: 'The part and everything below it disappear (mass, contact, motors); their feedback is lost.',
      limp: 'Motors stop producing torque; their encoders keep reporting.', unpower: 'Motors stop and their feedback is lost after a short delay; the joint gets some friction.',
      cut: 'The segment is shortened to the kept fraction; everything below it is removed.' };
    $('fdesc').textContent = hints[ftype];
  }
  function build() {
    const legs = LEGS.filter((l) => sel.has(l));
    let s = '';
    if (legs.length) {
      if (ftype === 'remove') s = 'trunc:' + (legs.length === 4 ? `ALL=${opt.level}` : legs.map((l) => `${l}=${opt.level}`).join(','));
      else if (ftype === 'limp' || ftype === 'unpower') s = opt.parts.size === 4 ? `${ftype}:${legs.join('+')}` : legs.map((l) => `${ftype}:${l}.${PARTS.filter((p) => opt.parts.has(p)).join('+')}`).join('; ');
      else if (ftype === 'cut') s = legs.map((l) => `cut:${l}.${opt.cutPart}@${opt.frac.toFixed(2)}`).join('; ');
    }
    $('ftext').value = s;
    updateButtons();
  }
  function updateButtons() { const has = $('ftext').value.trim().length > 0; $('b_now').disabled = !has || !ready; $('b_atreset').disabled = !has || !ready; }

  // ------------------------------------------------------------------ log, toast
  const logEl = $('log'); let logEmpty = true;
  function log(t, text, err) {
    if (logEmpty) { logEl.textContent = ''; logEmpty = false; }
    const li = document.createElement('li');
    const tm = document.createElement('span'); tm.className = 'tm'; tm.textContent = t === null ? '' : `${t.toFixed(2)} s`;
    const tx = document.createElement('span'); tx.textContent = text; if (err) tx.className = 'err';
    li.append(tm, tx); logEl.prepend(li);
    while (logEl.children.length > 60) logEl.lastChild.remove();
  }
  let toastTimer = 0;
  function toast(text) { const t = $('toast'); t.textContent = text; t.classList.add('on'); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('on'), 2600); }

  // ------------------------------------------------------------------ command input
  const keys = new Set();
  const vxEl = $('vx'), wzEl = $('wz');
  function vxMax() { return $('vx_ext').checked ? 0.5 : 0.3; }
  function rawCommand() {
    let vx = +vxEl.value, wz = +wzEl.value;
    if (keys.has('w')) vx = 0.3; if (keys.has('s')) vx = -0.3;
    if (keys.has('a')) wz = 0.3; if (keys.has('d')) wz = -0.3;
    return [Math.max(-vxMax(), Math.min(vxMax(), vx)), Math.max(-0.5, Math.min(0.5, wz))];
  }
  function command() { // = sim_node.command(): |v_x| < 0.1 -> standing [0,0,0]
    let [vx, wz] = rawCommand();
    if (Math.abs(vx) < VX_DEADZONE) { vx = 0; wz = 0; }
    return [vx, 0, wz];
  }
  function sliderLabels() {
    $('vx_o').textContent = (+vxEl.value).toFixed(2) + ' m/s'; $('wz_o').textContent = (+wzEl.value).toFixed(2) + ' rad/s';
  }
  vxEl.addEventListener('input', sliderLabels); wzEl.addEventListener('input', sliderLabels);
  $('vx_ext').addEventListener('change', () => { const m = vxMax(); vxEl.min = -m; vxEl.max = m; vxEl.value = Math.max(-m, Math.min(m, +vxEl.value)); sliderLabels(); });
  function stop() { vxEl.value = 0; wzEl.value = 0; sliderLabels(); }
  $('b_stop').addEventListener('click', stop);
  window.addEventListener('keydown', (e) => {
    const tag = (e.target && e.target.tagName) || '';
    if (tag === 'INPUT' && e.target.type === 'text') return;
    const k = e.key.toLowerCase();
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const onSlider = tag === 'INPUT' && e.target.type === 'range';
    const map = onSlider ? {} : { arrowup: 'w', arrowdown: 's', arrowleft: 'a', arrowright: 'd' };
    const kk = map[k] || k;
    if (['w', 'a', 's', 'd'].includes(kk)) { if (k.startsWith('arrow')) e.preventDefault(); keys.add(kk); }
    else if (k === ' ') { e.preventDefault(); keys.clear(); stop(); }
    else if (k === 'p') togglePause();
    else if (k === 'r') doReset();
  });
  window.addEventListener('keyup', (e) => { const k = e.key.toLowerCase(); const map = { arrowup: 'w', arrowdown: 's', arrowleft: 'a', arrowright: 'd' }; keys.delete(map[k] || k); });
  window.addEventListener('blur', () => keys.clear());

  // ------------------------------------------------------------------ simulation driver
  /* Fixed-step accumulator: the page clock (real time x speed) decides how many 20 ms control steps are due; the host keeps one step
     ahead of the display.  Every step's body poses come back (frame history), and the picture is interpolated at a render time that
     trails the newest physics state by one step, so 60 Hz and 120 Hz screens both see smooth motion and no step is dropped or repeated.
     If the device cannot keep up, the backlog is dropped (the simulation runs slower than real time instead of taking huge batches). */
  let rpc = null, hostInfo = null, ready = false, busy = false, running = !REF, speed = 1;
  let lastSnap = null, hist = [], tRender = 0, simClock = 0, stepsReq = 0, stepT0 = 0;
  const rtWin = { real: 0, sim: 0, val: 1 };
  let firstContactShown = false;
  const stats = { frames: 0, steps: 0, dropped: 0, gaps: 0 };

  function pushFrame(t, poses) {
    const last = hist[hist.length - 1];
    if (last && t <= last.t + 1e-9) hist[hist.length - 1] = { t, poses };
    else { if (last && t - last.t > DT * 1.5) stats.gaps++; hist.push({ t, poses }); }
    while (hist.length > 40) hist.shift();
  }
  function onSnapshot(snap, fresh) {
    lastSnap = snap;
    if (fresh) {
      hist = []; pushFrame(snap.t, snap.poses); tRender = snap.t; simClock = snap.t; stepT0 = snap.t; stepsReq = 0;
      trailReset(); firstContactShown = false; cam.snap = true;
    } else if (snap.frames) { for (const f of snap.frames) pushFrame(f.t, f.poses); }
    for (const a of snap.applied || []) {
      if (a.error) { log(a.t, 'rejected: ' + a.error, true); continue; }
      for (const f of a.faults) { log(a.t, describe(f)); toast(describe(f)); }
    }
    // visibility of removed / cut parts
    const hidden = new Set(snap.hidden);
    for (const [k, b] of Object.entries(robot.partOfBody)) { const m = robot.meshObj[b]; if (m) m.visible = !hidden.has(k); }
    for (const [k, holder] of Object.entries(robot.stubObj)) {
      const c = snap.cut[k];
      if (c && !holder.userData.f) {
        const s = robot.stubInfo[k];
        const mesh = new THREE.Mesh(stubGeometry(s, c.size), MAT.stub); mesh.castShadow = true;
        holder.add(mesh); holder.position.set(c.pos[0], c.pos[1], c.pos[2]); holder.userData.f = 1;
      }
      if (!c && holder.userData.f) { holder.clear(); holder.userData.f = 0; }
      holder.visible = !!c;
    }
    refreshMotors();
    hud(snap);
  }
  function hud(s) {
    const [vx, , wz] = command();
    $('h_t').textContent = s.t.toFixed(2);
    $('h_cmd').textContent = `${vx.toFixed(2)} m/s · ${wz.toFixed(2)} rad/s`;
    $('h_v').textContent = `${s.vx.toFixed(2)} m/s · ${s.wz.toFixed(2)} rad/s`;
    $('h_tilt').textContent = s.tilt.toFixed(1);
    const st = $('h_state');
    if (s.tilt > 85) { st.textContent = 'Tipped over: press Reset'; st.className = 'badge b-bad'; }
    else if (s.fallen) { st.textContent = `Upright · body touched ground at ${s.fallen[0].toFixed(1)} s`; st.className = 'badge b-note'; }
    else { st.textContent = 'Upright'; st.className = 'badge b-ok'; }
    if (s.fallen && !firstContactShown) { firstContactShown = true; log(s.fallen[0], s.fallen[1] === 'base_contact' ? 'body touched the ground' : 'body tilted past 85°'); }
    const o = s.options || {}, h = s.hh;
    $('h_hh').textContent = !o.headingHold ? (o.yawTrained === false ? 'heading hold: n/a' : 'heading hold: off')
      : !h || !h.eligible ? 'heading hold: on (straight driving only)' : h.pause ? 'heading hold: paused (motor dropped out)'
      : h.active ? `heading hold: correcting ${h.corr >= 0 ? '+' : ''}${h.corr.toFixed(2)} rad/s` : 'heading hold: locking heading';
    $('h_noise').style.display = o.obsNoise ? '' : 'none';
    const nx = s.pending && s.pending[0];
    $('h_next').textContent = nx ? `in ${Math.max(0, nx.t - s.t).toFixed(1)} s: ${nx.label || describe(nx.fault)}` : '';
  }
  async function call(op, args) { return rpc.call(op, args); }
  async function doReset(faults, schedule, keepRunning = true) {
    if (!ready) return;
    busy = true;
    try {
      const snap = await call('reset', { faults: faults || null, schedule: schedule || null });
      log(0, faults ? 'reset with damage' : 'reset: healthy robot');
      onSnapshot(snap, true);
      if (snap.error) log(0, 'rejected: ' + snap.error, true);
      if (keepRunning) setRunning(true);
    } finally { busy = false; }
  }
  function setRunning(on) { running = on; $('b_pause').textContent = on ? 'Pause' : 'Resume'; $('b_pause').classList.toggle('on', !on); }
  function togglePause() { setRunning(!running); }
  $('b_pause').addEventListener('click', togglePause);
  $('b_reset').addEventListener('click', () => doReset());
  $('b_slow').addEventListener('click', () => { speed = speed === 1 ? 0.5 : 1; $('b_slow').classList.toggle('on', speed !== 1); });
  $('b_cam').addEventListener('click', () => { cam.chase = !cam.chase; $('b_cam').classList.toggle('on', cam.chase); cam.az = cam.chase ? 0 : CAM0.az; });
  $('ftext').addEventListener('input', updateButtons);
  $('b_clear').addEventListener('click', () => { sel.clear(); drawPicker(); build(); });
  $('b_now').addEventListener('click', async () => {
    const text = $('ftext').value.trim(); if (!text || !ready) return;
    while (busy) await new Promise((r) => setTimeout(r, 5));
    busy = true;
    try { const r = await call('fault', { text }); if (!r.ok) log(r.snapshot.t, 'rejected: ' + r.error, true); onSnapshot(r.snapshot, false); }
    finally { busy = false; }
  });
  $('b_atreset').addEventListener('click', async () => { const text = $('ftext').value.trim(); if (text) { while (busy) await new Promise((r) => setTimeout(r, 5)); doReset(text); } });

  // ------------------------------------------------------------------ scenarios
  const PRESETS = [
    { id: 'healthy', title: 'Healthy drive', desc: 'Drives straight at 0.3 m/s. Steer with A / D or the slider.', vx: 0.3, wz: 0 },
    { id: 'lose-front-right-calf', title: 'Drive, then lose the front-right calf', desc: 'At 3 s everything below the front-right thigh is gone.', vx: 0.3, wz: 0, at: [[3.0, 'trunc:FR=3']] },
    { id: 'lose-all-wheels', title: 'Lose all four wheels while driving', desc: 'At 3 s every wheel comes off; it has to walk on the bare wheel mounts.', vx: 0.3, wz: 0, at: [[3.0, 'trunc:ALL=1']] },
    { id: 'unplug-front-left-leg', title: 'Front-left leg unplugged while driving', desc: 'At 3 s the whole front-left leg loses power and feedback.', vx: 0.3, wz: 0, at: [[3.0, 'unpower:FL']] },
    { id: 'lose-front-left-leg', title: 'Lose the whole front-left leg', desc: 'At 3 s the front-left leg is removed at the hip.', vx: 0.3, wz: 0, at: [[3.0, 'trunc:FL=4']] },
    { id: 'two-calves', title: 'Start with two calves missing', desc: 'Front-left and rear-left calves are gone from the start.', vx: 0.3, wz: 0, born: 'trunc:FL=3,RL=3' },
    { id: 'two-diagonal-calves', title: 'Start with two diagonal calves missing', desc: 'Front-left and rear-right calves are gone; two wheels remain.', vx: 0.3, wz: 0, born: 'trunc:FL=3,RR=3' },
    { id: 'limp-rear-right-calf', title: 'Rear-right calf goes limp', desc: 'At 3 s the rear-right calf motor stops producing torque.', vx: 0.3, wz: 0, at: [[3.0, 'limp:RR.calf']] },
  ];
  function drawPresets() {
    const box = $('presets'); box.textContent = '';
    for (const p of PRESETS) {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'preset';
      const t = document.createElement('b'); t.textContent = p.title; const d = document.createElement('small'); d.textContent = p.desc;
      b.append(t, d);
      b.addEventListener('click', () => runPreset(p));
      box.appendChild(b);
    }
  }
  async function runPreset(p) {
    while (busy) await new Promise((r) => setTimeout(r, 5));
    if ($('vx_ext').checked === false && Math.abs(p.vx) > 0.3) { $('vx_ext').checked = true; $('vx_ext').dispatchEvent(new Event('change')); }
    vxEl.value = p.vx; wzEl.value = p.wz; sliderLabels();
    await doReset(p.born || null, (p.at || []).map(([t2, f]) => ({ t: t2, fault: f, label: describe(f) })));
    log(0, 'scenario: ' + p.title);
  }

  // ------------------------------------------------------------------ settings (launch defaults of the local sim2sim)
  async function setOption(o) {
    if (!ready) return;
    while (busy) await new Promise((r) => setTimeout(r, 5));
    busy = true;
    try { const r = await call('options', o); syncOptions(r); log(lastSnap ? lastSnap.t : 0, `heading hold ${r.headingHold ? 'on' : 'off'}, training observation noise ${r.obsNoise ? 'on' : 'off'}`); }
    finally { busy = false; }
  }
  function syncOptions(o) { $('opt_hh').checked = !!o.headingHold; $('opt_hh').disabled = o.yawTrained === false; $('opt_noise').checked = !!o.obsNoise; }
  $('opt_hh').addEventListener('change', () => setOption({ headingHold: $('opt_hh').checked }));
  $('opt_noise').addEventListener('change', () => setOption({ obsNoise: $('opt_noise').checked }));
  let meshHi = false;
  async function loadMeshes(hi) {
    const [raw, man] = await fetchAll([[hi ? 'assets/meshes_hi.bin.gz' : 'assets/meshes.bin', 'arraybuffer', hi ? 7834399 : 2274804],
      [hi ? 'assets/meshes_hi.json' : 'assets/meshes.json', 'json', 8000]], () => {});
    return buildMeshes(man, hi ? await gunzip(raw) : raw);
  }
  $('opt_mesh').addEventListener('change', async () => {
    const hi = $('opt_mesh').checked;
    if (!ready || hi === meshHi) return;
    try {
      const geoms = await loadMeshes(hi);
      hostInfo.bodyNames.forEach((name, b) => { const m = robot.meshObj[b]; if (m && geoms[name]) { const old = m.geometry; m.geometry = geoms[name]; old.dispose(); } });
      meshHi = hi; log(lastSnap ? lastSnap.t : 0, hi ? 'full-detail meshes' : 'light meshes');
    } catch (e) { $('opt_mesh').checked = meshHi; log(null, 'mesh switch failed: ' + e.message, true); }
  });

  // ------------------------------------------------------------------ main loop
  const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
  // steps per request: enough to keep real time at low frame rates, bounded by ~30 ms of simulation work
  function maxSteps() { const ms = lastSnap && lastSnap.stepMs > 0 ? lastSnap.stepMs : 2; return Math.max(2, Math.min(MAX_STEPS_PER_FRAME, Math.floor(30 / ms))); }
  let lastNow = performance.now(), rtShown = 0, dbgShown = 0;
  const DEBUG = /[?&]debug\b/.test(location.search);
  function poseAt(t, out) {   // interpolated poses at time t from the frame history
    let i = hist.length - 1;
    while (i > 0 && hist[i - 1].t >= t) i--;
    if (i === 0 || t >= hist[hist.length - 1].t) { const f = t >= hist[hist.length - 1].t ? hist[hist.length - 1] : hist[0]; return [f.poses, f.poses, 0]; }
    const A = hist[i - 1], B = hist[i];
    return [A.poses, B.poses, (t - A.t) / Math.max(B.t - A.t, 1e-9)];
  }
  function frame(now) {
    requestAnimationFrame(frame);
    const dtReal = Math.min((now - lastNow) / 1000, 0.1); lastNow = now;
    stats.frames++;
    if (ready && running && !document.hidden && hist.length) {
      simClock += dtReal * speed;
      tRender += dtReal * speed;
      if (!busy) {
        const due = Math.floor((simClock - stepT0) / DT + 1e-6) + 1 - stepsReq;   // keep one step ahead of the clock
        const n = Math.min(due, maxSteps());
        if (due > maxSteps()) { stats.dropped += due - maxSteps(); simClock = stepT0 + (stepsReq + n - 1) * DT; }
        if (n > 0) {
          busy = true; stepsReq += n; stats.steps += n;
          const t0 = hist[hist.length - 1].t;
          call('advance', { n, cmd: command() }).then((snap) => { rtWin.sim += snap.t - t0; onSnapshot(snap, false); }, (e) => { log(null, 'simulation error: ' + e.message, true); setRunning(false); })
            .finally(() => { busy = false; });
        }
      }
      rtWin.real += dtReal;
      if (rtWin.real >= 1) { rtWin.val = rtWin.sim / rtWin.real; rtWin.real = 0; rtWin.sim = 0; }
    }
    if (hist.length) {
      const tLatest = hist[hist.length - 1].t, target = tLatest - DT;
      if (!running || Math.abs(target - tRender) > 0.25) tRender = running ? target : tLatest;
      else tRender += (target - tRender) * (1 - Math.exp(-dtReal * 3));     // gentle servo, no visible speed change
      tRender = Math.min(Math.max(tRender, hist[0].t), tLatest);
      const [P, Q, al] = poseAt(tRender);
      for (let b = 1; b < robot.groups.length; b++) {
        const g = robot.groups[b], o = 7 * b;
        g.position.set(P[o] + al * (Q[o] - P[o]), P[o + 1] + al * (Q[o + 1] - P[o + 1]), P[o + 2] + al * (Q[o + 2] - P[o + 2]));
        qa.set(P[o + 4], P[o + 5], P[o + 6], P[o + 3]); qb.set(Q[o + 4], Q[o + 5], Q[o + 6], Q[o + 3]);
        g.quaternion.copy(qa.slerp(qb, al));
      }
      const bp = robot.groups[robot.base].position, bq = robot.groups[robot.base].quaternion;
      const k = cam.snap || REF ? 1 : 1 - Math.exp(-dtReal / cam.TAU);
      cam.target.x += (bp.x - cam.target.x) * k; cam.target.y += (bp.y - cam.target.y) * k; cam.target.z += (bp.z - cam.target.z) * k;
      const hd = Math.atan2(2 * (bq.w * bq.z + bq.x * bq.y), 1 - 2 * (bq.y * bq.y + bq.z * bq.z));
      let dh = hd - cam.heading; dh = Math.atan2(Math.sin(dh), Math.cos(dh)); cam.heading += cam.snap ? dh : dh * (1 - Math.exp(-dtReal / 0.4));
      cam.snap = false;
      if (running) trailPush(bp.x, bp.y);
    }
    if (DEBUG && now - dbgShown > 1000) { dbgShown = now; console.info('[relimb] t', hist.length ? hist[hist.length - 1].t.toFixed(2) : '-', 'render', tRender.toFixed(3), 'busy', busy, 'rt', rtWin.val.toFixed(2), 'stepMs', lastSnap && lastSnap.stepMs.toFixed(2), JSON.stringify(stats)); }
    placeCamera();
    renderer.render(scene, camera);
    if (REF && hist.length && !window.__refFrames) window.__refFrames = 0;
    if (REF && hist.length) window.__refFrames++;
    if (now - rtShown > 500 && ready && !REF) {
      rtShown = now;
      const target = running ? speed : 0;
      $('rt').textContent = !running ? 'paused' : rtWin.val < 0.93 * target ? `running at ${rtWin.val.toFixed(2)}× (device limit)` : `${target === 1 ? 'real time' : '0.5× slow motion'}`;
    }
  }

  // ------------------------------------------------------------------ meshes: high detail (gzip, decompressed in the browser) or light
  async function gunzip(buf) {
    const u = new Uint8Array(buf);
    if (!(u[0] === 0x1f && u[1] === 0x8b)) return buf;            // the server already decoded it
    return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  }
  function wantHiDetail() {
    if (QS.get('mesh') === 'lo') return false;
    if (QS.get('mesh') === 'hi') return true;
    if (typeof DecompressionStream === 'undefined') return false;
    const small = Math.min(screen.width, screen.height) < 700, touch = (navigator.maxTouchPoints || 0) > 0;
    return !(small && touch);
  }

  // ------------------------------------------------------------------ boot
  if (REF) document.body.classList.add('ref');
  drawType(); build(); drawMini(); drawPresets(); sliderLabels(); resize();
  requestAnimationFrame(frame);
  (async () => {
    try {
      if (location.protocol === 'file:') throw new Error('This page must be served over HTTP (for example: python3 -m http.server in this folder), not opened as a file.');
      const hi = wantHiDetail();
      const list = [['vendor/mujoco.wasm', 'arraybuffer', 10143561], ['assets/rt.dat', 'arraybuffer', 2644092],
        hi ? ['assets/meshes_hi.bin.gz', 'arraybuffer', 7834413] : ['assets/meshes.bin', 'arraybuffer', 2274804],
        ['assets/web_constants.json', 'json', 6000],
        [hi ? 'assets/meshes_hi.json' : 'assets/meshes.json', 'json', 8000]];
      const [wasm, rt, mraw, constants, mman] = await fetchAll(list, (f) => { $('ld_bar').style.width = (100 * f).toFixed(0) + '%'; });
      const { pbin, xml, pman } = unpackRT(rt);
      $('ld_msg').textContent = 'Starting the physics engine…';
      const mbin = hi ? await gunzip(mraw) : mraw;
      const LD = constants.launch_defaults || {};
      if (LD.camera && !REF) { CAM0.az = LD.camera.azimuth; CAM0.el = LD.camera.elevation; CAM0.dist = LD.camera.distance; Object.assign(cam, { az: CAM0.az, el: CAM0.el, dist: CAM0.dist }); }
      const ref = REF ? { faults: QS.get('fault') || null } : null;
      if (REF) { cam.az = +(QS.get('az') || 135); cam.el = +(QS.get('el') || -20); cam.dist = +(QS.get('dist') || 2); }
      rpc = await startHost({ wasm, xml, constants, policyManifest: pman, policyBin: pbin, ref });
      hostInfo = rpc.info;
      buildRobot(hostInfo, buildMeshes(mman, mbin));
      meshHi = hi; $('opt_mesh').checked = hi; $('opt_mesh').disabled = typeof DecompressionStream === 'undefined';
      drawPicker(); syncOptions(hostInfo.options);
      ready = true; updateButtons();
      onSnapshot(hostInfo.snapshot, true);
      $('loading').style.display = 'none';
      log(0, `ready: ${hostInfo.policy}, physics in ${rpc.mode === 'worker' ? 'a Web Worker' : 'the main thread'}, ${hi ? 'full-detail' : 'light'} meshes`);
      console.info('[relimb] ready;', rpc.mode, hi ? 'hi' : 'lo');
      const want = PRESETS.find((p) => '#' + p.id === location.hash);   // deep link, e.g. index.html#lose-all-wheels
      if (want && !REF) runPreset(want);
    } catch (e) {
      console.error(e);
      $('ld_msg').textContent = 'Could not start the simulation.';
      $('ld_sub').textContent = String(e.message || e);
      $('ld_bar').style.background = '#d64545';
    }
  })();
  document.addEventListener('visibilitychange', () => { lastNow = performance.now(); });
}
