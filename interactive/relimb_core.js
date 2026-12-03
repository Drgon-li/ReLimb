/* ReLimb interactive simulation core (no rendering): MuJoCo (WebAssembly) physics, the deployment observation pipeline and
   the policy forward pass.  A line-by-line port of the Python sim-to-sim reference:
     Sim     <- sim_core.Sim     (20 ms control step, 4 x 5 ms physics substeps, PD with DC-motor torque box, actuator lag
                                  queue, wheel velocity actuators with DC limits, packet delay 1, feedback-loss announce delay
                                  U{8..16} steps, NaN poisoning of invalid slots, training observation noise, fault semantics)
     Runner  <- runner_np.PacketCacheRunner (legal-packet cache, online flags, 5-frame history, action scaling/clipping)
     Policy  <- the exported ONNX actor (mirror-averaged; evaluated here in plain JavaScript)
   Float32 rounding follows numpy step by step (Math.fround), double-precision parts follow numpy's double arithmetic.
   Works in a browser window, a Web Worker, and Node (parity tests). */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.ReLimbCore = api;
})(typeof self !== 'undefined' ? self : globalThis, function () {
  'use strict';

  const LEGS = ['FL', 'FR', 'RL', 'RR'];
  const PARTS = ['thigh', 'calf', 'steer', 'wheel'];
  const JOINTS = [];
  for (const l of LEGS) for (const p of ['thigh', 'calf', 'steer']) JOINTS.push(l + '_' + p);
  for (const l of LEGS) JOINTS.push(l + '_wheel');
  const JIDX = {};
  for (const l of LEGS) for (const p of PARTS) JIDX[l + '_' + p] = JOINTS.indexOf(l + '_' + p);
  const OUTAGE_MODES = ['normal', 'unpowered', 'hold_target'];
  const MODEL_FIELDS = ['body_mass', 'body_inertia', 'geom_contype', 'geom_conaffinity', 'geom_pos', 'geom_size', 'dof_frictionloss',
    'dof_damping', 'actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange', 'geom_rgba', 'geom_group'];
  const f32 = Math.fround;
  const F025 = f32(0.25), F005 = f32(0.05), F01 = f32(0.1);

  // ------------------------------------------------------------------ random numbers
  /** sfc32 generator; uniform/integers follow numpy's Generator semantics (high exclusive for integers). */
  class Rng {
    constructor(seed) {
      let s = (seed >>> 0) || 0x9e3779b9;
      const sm = () => { s = (s + 0x9e3779b9) | 0; let z = s; z = Math.imul(z ^ (z >>> 16), 0x85ebca6b); z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35); return (z ^ (z >>> 16)) >>> 0; };
      this.a = sm(); this.b = sm(); this.c = sm(); this.d = sm();
      for (let i = 0; i < 12; i++) this.u32();
    }
    u32() {
      const t = (((this.a + this.b) | 0) + this.d) | 0;
      this.d = (this.d + 1) | 0; this.a = this.b ^ (this.b >>> 9); this.b = (this.c + (this.c << 3)) | 0;
      this.c = (this.c << 21) | (this.c >>> 11); this.c = (this.c + t) | 0;
      return t >>> 0;
    }
    random() { return ((this.u32() >>> 5) * 67108864 + (this.u32() >>> 6)) / 9007199254740992; }
    uniform(lo, hi) { return lo + (hi - lo) * this.random(); }
    uniformArray(lo, hi, n) { const a = new Float64Array(n); for (let i = 0; i < n; i++) a[i] = this.uniform(lo, hi); return a; }
    integers(lo, hi) { return lo + Math.floor(this.random() * (hi - lo)); }
  }

  /** Replays the draws of the Python reference (parity tests): every call must match kind and bounds. */
  class ReplayRng {
    constructor(log) { this.log = log; this.i = 0; }
    _take(kind, lo, hi) {
      const e = this.log[this.i++];
      if (!e || e[0] !== kind || e[1] !== lo || e[2] !== hi) throw new Error(`rng replay mismatch at draw ${this.i - 1}: wanted ${kind}(${lo},${hi}), log has ${JSON.stringify(e && e.slice(0, 3))}`);
      return e[3];
    }
    uniform(lo, hi) { return this._take('u', lo, hi); }
    uniformArray(lo, hi, n) { const v = this._take('ua', lo, hi); if (v.length !== n) throw new Error('rng replay: size'); return Float64Array.from(v); }
    integers(lo, hi) { return this._take('i', lo, hi); }
  }

  // ------------------------------------------------------------------ policy
  /** Mirror-averaged actor (same graph as the exported ONNX; see build_tools/make_policy_bin.py). */
  class Policy {
    constructor(manifest, buffer) {
      const T = {};
      for (const t of manifest.tensors) {
        T[t.name] = t.dtype === 'f32' ? new Float32Array(buffer, t.offset, t.nbytes / 4) : new Int32Array(buffer, t.offset, t.nbytes / 4);
      }
      this.name = manifest.display_name;
      this.obsSrc = T.obs_src; this.obsSign = T.obs_sign; this.mean = T['obs_normalizer._mean']; this.div = T['onnx::Div_90'];
      this.actSrc = T.act_src; this.actSign = T.act_sign;
      const L = (w, b) => ({ W: T[w], b: T[b], nout: T[b].length, nin: T[w].length / T[b].length });
      this.enc = [L('encoder.0.weight', 'encoder.0.bias'), L('encoder.2.weight', 'encoder.2.bias'), L('encoder.4.weight', 'encoder.4.bias'), L('encoder.6.weight', 'encoder.6.bias')];
      this.truncHead = L('trunc_head.weight', 'trunc_head.bias');
      this.ztHead = L('zero_torque_head.weight', 'zero_torque_head.bias');
      this.mlp = [L('mlp.0.weight', 'mlp.0.bias'), L('mlp.2.weight', 'mlp.2.bias'), L('mlp.4.weight', 'mlp.4.bias'), L('mlp.6.weight', 'mlp.6.bias')];
      this.obsDim = this.mean.length;
      const mk = (n) => [new Float32Array(n), new Float32Array(n)];
      this.buf = { x: mk(this.obsDim), h: [mk(512), mk(512)], cat: mk(164), tr: mk(20), zt: mk(16), out: mk(16) };
      this.action = new Float32Array(16);
    }
    static gemm(L, x0, x1, y0, y1, elu) {
      const W = L.W, b = L.b, nin = L.nin, nout = L.nout;
      for (let j = 0; j < nout; j++) {
        let s0 = 0, s1 = 0; const r = j * nin;
        for (let i = 0; i < nin; i++) { const w = W[r + i]; s0 += w * x0[i]; s1 += w * x1[i]; }
        let v0 = f32(f32(s0) + b[j]), v1 = f32(f32(s1) + b[j]);
        if (elu) { if (!(v0 > 0)) v0 = f32(Math.expm1(v0)); if (!(v1 > 0)) v1 = f32(Math.expm1(v1)); }
        y0[j] = v0; y1[j] = v1;
      }
    }
    forward(obs) {
      const B = this.buf, n = this.obsDim, x0 = B.x[0], x1 = B.x[1];
      for (let i = 0; i < n; i++) {
        const m = this.obsSrc[i];
        x0[i] = f32(f32(obs[i] - this.mean[i]) / this.div[i]);
        x1[i] = f32(f32(f32(obs[m] * this.obsSign[i]) - this.mean[i]) / this.div[i]);
      }
      // encoder 425-512-256-128-128 (ELU between, none after the last layer)
      const e = this.enc;
      const h0 = [B.h[0][0].subarray(0, 512), B.h[0][1].subarray(0, 512)];
      const h1 = [B.h[1][0].subarray(0, 256), B.h[1][1].subarray(0, 256)];
      Policy.gemm(e[0], x0, x1, h0[0], h0[1], true);
      Policy.gemm(e[1], h0[0], h0[1], h1[0], h1[1], true);
      const h2 = [B.h[0][0].subarray(0, 128), B.h[0][1].subarray(0, 128)];
      Policy.gemm(e[2], h1[0], h1[1], h2[0], h2[1], true);
      const z = [B.cat[0].subarray(0, 128), B.cat[1].subarray(0, 128)];
      Policy.gemm(e[3], h2[0], h2[1], z[0], z[1], false);
      Policy.gemm(this.truncHead, z[0], z[1], B.tr[0], B.tr[1], false);
      Policy.gemm(this.ztHead, z[0], z[1], B.zt[0], B.zt[1], false);
      for (let r = 0; r < 2; r++) {
        const cat = B.cat[r], tr = B.tr[r], zt = B.zt[r];
        for (let g = 0; g < 4; g++) {          // softmax over 5 levels per leg
          let mx = -Infinity; for (let k = 0; k < 5; k++) mx = Math.max(mx, tr[g * 5 + k]);
          let s = 0; const ex = [0, 0, 0, 0, 0];
          for (let k = 0; k < 5; k++) { ex[k] = Math.exp(tr[g * 5 + k] - mx); s += ex[k]; }
          for (let k = 0; k < 5; k++) cat[128 + g * 5 + k] = f32(ex[k] / s);
        }
        for (let k = 0; k < 16; k++) cat[148 + k] = f32(1 / (1 + Math.exp(-zt[k])));
      }
      const m = this.mlp;
      const a0 = [B.h[0][0].subarray(0, 512), B.h[0][1].subarray(0, 512)];
      const a1 = [B.h[1][0].subarray(0, 256), B.h[1][1].subarray(0, 256)];
      Policy.gemm(m[0], B.cat[0], B.cat[1], a0[0], a0[1], true);
      Policy.gemm(m[1], a0[0], a0[1], a1[0], a1[1], true);
      const a2 = [B.h[0][0].subarray(0, 128), B.h[0][1].subarray(0, 128)];
      Policy.gemm(m[2], a1[0], a1[1], a2[0], a2[1], true);
      Policy.gemm(m[3], a2[0], a2[1], B.out[0], B.out[1], false);
      const o0 = B.out[0], o1 = B.out[1], a = this.action;
      for (let k = 0; k < 16; k++) a[k] = f32(f32(o0[k] + f32(o1[this.actSrc[k]] * this.actSign[k])) * 0.5);
      return a;
    }
  }

  // ------------------------------------------------------------------ deployment runner (runner_np.PacketCacheRunner)
  class Runner {
    constructor(C) {
      this.defaultQ = Float32Array.from(C.default_q);
      this.legScale = Float32Array.from(C.leg_scale);
      this.legLo = Float32Array.from(C.leg_lo);
      this.legHi = Float32Array.from(C.leg_hi);
      this.wheelScale = f32(C.wheel_scale);
      this.wheelClip = f32(C.wheel_clip);
      this.terms = C.terms.map(([k, n, s]) => [k, n | 0, s]);
      this.history = C.history | 0;
      this.obsDim = this.terms.reduce((s, t) => s + t[1], 0) * this.history;
      this.reset();
    }
    reset() {
      this.buffers = null; this.qHeld = null; this.dqHeld = null;
      this.everInvalid = new Uint8Array(16);
      this.lastAction = new Float32Array(16);
      this.lastLegTarget = new Float32Array(12);     // canonical zero previous target on the first step
      this.lastWheelTarget = new Float32Array(4);
      this.lastObs = null;
    }
    ingest(s) {
      const valid = s.valid;
      for (let i = 0; i < 16; i++) if (valid[i] && !(Number.isFinite(s.q[i]) && Number.isFinite(s.dq[i]))) throw new Error('non-finite q/dq on a slot flagged valid');
      if (this.qHeld === null) {
        for (let i = 0; i < 16; i++) if (!valid[i]) throw new Error('first step after reset() needs a legal packet from all 16 motors');
        this.qHeld = Float32Array.from(s.q); this.dqHeld = Float32Array.from(s.dq);
      } else {
        for (let i = 0; i < 16; i++) if (valid[i]) { this.qHeld[i] = s.q[i]; this.dqHeld[i] = s.dq[i]; }
      }
      for (let i = 0; i < 16; i++) if (!valid[i]) this.everInvalid[i] = 1;
    }
    frame(s) {
      this.ingest(s);
      const on = s.online, q = this.qHeld, dq = this.dqHeld, dq0 = this.defaultQ;
      const f = {
        base_ang_vel: new Float32Array(3), projected_gravity: Float32Array.from(s.gravity), command: Float32Array.from(s.command),
        leg_pos: new Float32Array(12), joint_vel: new Float32Array(16), actions: Float32Array.from(this.lastAction),
        efference: new Float32Array(16), online: Float32Array.from(on),
      };
      for (let i = 0; i < 3; i++) f.base_ang_vel[i] = f32(s.gyro[i] * F025);
      for (let i = 0; i < 12; i++) f.leg_pos[i] = f32(f32(q[i] - dq0[i]) * on[i]);
      for (let i = 0; i < 16; i++) f.joint_vel[i] = f32(f32(dq[i] * on[i]) * F005);
      for (let i = 0; i < 12; i++) f.efference[i] = f32(this.lastLegTarget[i] - q[i]);
      for (let w = 0; w < 4; w++) f.efference[12 + w] = f32(F01 * f32(this.lastWheelTarget[w] - dq[12 + w]));
      return f;
    }
    stack(f) {
      const H = this.history;
      if (this.buffers === null) {
        this.buffers = {};
        for (const [k, n] of this.terms) { const b = new Float32Array(H * n); for (let h = 0; h < H; h++) b.set(f[k], h * n); this.buffers[k] = b; }
      } else {
        for (const [k, n] of this.terms) { const b = this.buffers[k]; b.copyWithin(0, n); b.set(f[k], (H - 1) * n); }
      }
      const obs = new Float32Array(this.obsDim); let o = 0;
      for (const [k] of this.terms) { obs.set(this.buffers[k], o); o += this.buffers[k].length; }
      this.lastObs = obs;
      return obs;
    }
    recordAction(a) {
      this.lastAction = Float32Array.from(a);
      for (let i = 0; i < 12; i++) {
        const v = f32(this.defaultQ[i] + f32(this.legScale[i] * this.lastAction[i]));
        this.lastLegTarget[i] = Math.min(Math.max(v, this.legLo[i]), this.legHi[i]);
      }
      for (let w = 0; w < 4; w++) {
        const v = f32(this.wheelScale * this.lastAction[12 + w]);
        this.lastWheelTarget[w] = Math.min(Math.max(v, -this.wheelClip), this.wheelClip);
      }
    }
  }

  // ------------------------------------------------------------------ heading hold (heading_hold.py, real-robot outer loop)
  /* Line-by-line port of rebal_sim2sim/heading_hold.py (byte copy of the real robot's relimb_runtime/heading_hold.py):
       w_z_eff = w_z_cmd + clip(k * wrap(psi_ref - psi), +-max_rate) while ACTIVE (straight driving, not paused, not a reset tick)
     Only w_z of the command fed to the policy changes; enabled = false is the shadow mode (computed, never applied). */
  const RESET_NONE = 0, RESET_FIRST = 1, RESET_ENTER = 2, RESET_VX = 3, RESET_PAUSE_END = 4;
  const TRIG_ONLINE = 1, TRIG_DISTURB = 2;
  const RAD2DEG = 180.0 / Math.PI;     // = CPython math.degrees
  const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));
  function yawFromQuat(q) {
    const w = +q[0], x = +q[1], y = +q[2], z = +q[3];
    const n = w * w + x * x + y * y + z * z;
    if (!(n > 0.0 && Number.isFinite(n))) return NaN;
    return Math.atan2(2.0 * (w * z + x * y), n - 2.0 * (y * y + z * z));
  }
  function headingHoldConfig(o = {}) {
    return Object.assign({ enabled: true, k: 1.0, max_rate: 0.5, straight: 0.05, vx_min: 0.1, vx_reset: 0.05, pause_s: 1.5, dt: 0.02,
      online_pause: true, disturb: false, disturb_tilt_deg: 10.0, disturb_rate: 0.5, sign_check: true, sign_check_rate: 0.15,
      sign_check_min: 10, sign_check_ratio: 4.0 }, o);
  }
  class HeadingHold {
    constructor(cfg) { this.cfg = headingHoldConfig(cfg); this.signFault = false; this.signAgree = 0; this.signDisagree = 0; this.reset(); }
    get pauseTicks() { return Math.round(this.cfg.pause_s / this.cfg.dt); }
    reset() {
      this.first = true; this.psiRef = 0.0; this.vxRef = 0.0; this.prevEligible = false; this.prevOnline = null;
      this.pauseLeft = 0; this.pauseReason = 0; this.wasPaused = false; this.prevPsi = null;
    }
    static tiltDeg(g) { return Math.acos(Math.max(-1.0, Math.min(1.0, -(+g[2])))) * RAD2DEG; }
    _signCheck(psi, g, w) {
      const c = this.cfg, prev = this.prevPsi;
      this.prevPsi = psi;
      if (!c.sign_check || this.signFault || prev === null || g == null || w == null) return;
      const g0 = +g[0], g1 = +g[1], g2 = +g[2], w0 = +w[0], w1 = +w[1], w2 = +w[2];
      if (![g0, g1, g2, w0, w1, w2].every(Number.isFinite) || HeadingHold.tiltDeg(g) >= 30.0) return;
      const wzWorld = -(g0 * w0 + g1 * w1 + g2 * w2);
      const dpsi = wrapAngle(psi - prev) / c.dt;
      if (Math.abs(wzWorld) < c.sign_check_rate || Math.abs(dpsi) < c.sign_check_rate) return;
      if ((wzWorld > 0) === (dpsi > 0)) this.signAgree += 1; else this.signDisagree += 1;
      if (this.signDisagree >= c.sign_check_min && this.signDisagree > c.sign_check_ratio * this.signAgree) this.signFault = true;
    }
    step(command, quat, online = null, gravity = null, gyro = null, triggerExt = 0) {
      const c = this.cfg;
      const vx = +command[0], wz = +command[2];
      const psi = yawFromQuat(quat);
      const first = this.first; this.first = false;
      const eligible = Math.abs(vx) >= c.vx_min && Math.abs(wz) <= c.straight;
      let trig = triggerExt | 0;
      const on = online == null ? null : Float64Array.from(online);
      if (c.online_pause && on !== null && this.prevOnline !== null && !first) {
        for (let i = 0; i < on.length; i++) if (this.prevOnline[i] > 0.5 && on[i] < 0.5) { trig |= TRIG_ONLINE; break; }
      }
      if (on !== null) this.prevOnline = on.slice();
      if (c.disturb && gravity != null && gyro != null) {
        if (HeadingHold.tiltDeg(gravity) > c.disturb_tilt_deg || Math.max(Math.abs(+gyro[0]), Math.abs(+gyro[1])) > c.disturb_rate) trig |= TRIG_DISTURB;
      }
      if (trig) { this.pauseReason = this.pauseLeft > 0 ? (this.pauseReason | trig) : trig; this.pauseLeft = this.pauseTicks; }
      const paused = this.pauseLeft > 0;
      let reset, follow, psiRef;
      if (!Number.isFinite(psi)) { reset = RESET_NONE; follow = true; psiRef = this.psiRef; }
      else {
        this._signCheck(psi, gravity, gyro);
        if (first) reset = RESET_FIRST;
        else if (!paused && this.wasPaused) reset = RESET_PAUSE_END;
        else if (eligible && !this.prevEligible) reset = RESET_ENTER;
        else if (eligible && this.prevEligible && Math.abs(vx - this.vxRef) >= c.vx_reset) reset = RESET_VX;
        else reset = RESET_NONE;
        follow = reset !== RESET_NONE || !eligible || paused || this.signFault;
        if (follow) { this.psiRef = psi; this.vxRef = vx; }
        psiRef = this.psiRef;
      }
      const err = Number.isFinite(psi) ? wrapAngle(psiRef - psi) : 0.0;
      const active = eligible && !paused && !follow;
      const raw = c.k * err;
      const corr = active ? Math.min(Math.max(raw, -c.max_rate), c.max_rate) : 0.0;
      const applied = active && !!c.enabled;
      const wzEff = applied ? wz + corr : wz;
      const out = { wzEff, corr, applied, active, eligible, psi, psiRef, err, pauseLeft: 0, pause: paused ? this.pauseReason : 0, trigger: trig, reset, signFault: this.signFault };
      this.prevEligible = eligible;
      this.wasPaused = paused;
      if (this.pauseLeft > 0) { this.pauseLeft -= 1; if (this.pauseLeft === 0) this.pauseReason = 0; }
      out.pauseLeft = this.pauseLeft;
      return out;
    }
  }

  // ------------------------------------------------------------------ simulation (sim_core.Sim)
  class Sim {
    /** mj: loaded MuJoCo module; C: web_constants.json; xml: s3_web.xml text; policy: Policy (or {forward}); opts: {rng, obsNoise, poison, applyYaw} */
    constructor(mj, C, xml, policy, opts = {}) {
      this.mj = mj; this.C = C; this.policy = policy;
      const S = C.sim;
      this.cfg = S.act;
      this.dtCtrl = +S.dt_ctrl; this.nsub = S.nsub | 0;
      this.initZ = +S.init_z; this.announceRng = S.announce;
      this.noise = S.noise; this.noiseScale = S.noise_scale;
      this.packetDelay = S.packet_delay | 0;
      if (JSON.stringify(S.joints) !== JSON.stringify(JOINTS)) throw new Error('joint order differs');
      this.pose0 = Float32Array.from(C.default_q);
      this.runner = new Runner(C);
      this.rng = opts.rng || new Rng(opts.seed || 1);
      this.obsNoise = opts.obsNoise !== undefined ? !!opts.obsNoise : true;
      this.poison = opts.poison !== undefined ? !!opts.poison : true;
      this.applyYaw = opts.applyYaw !== undefined ? !!opts.applyYaw : true;
      this.heading = opts.heading || null;     // HeadingHold wired as sim_node._robot_state_hh (null = no outer loop)
      this.hh = null;
      const m = this.m = mj.MjModel.from_xml_string(xml);
      const id = (type, name) => { const i = mj.mj_name2id(m, mj.mjtObj[type].value, name); if (i < 0) throw new Error('missing ' + name); return i; };
      // = sim_core.build_model edits on the compiled model
      for (const l of LEGS) for (const p of ['thigh', 'calf', 'steer']) {
        const a = id('mjOBJ_ACTUATOR', `${l}_${p}`);
        m.actuator_ctrlrange[2 * a] = -1e3; m.actuator_ctrlrange[2 * a + 1] = 1e3;
        m.actuator_forcerange[2 * a] = -1e3; m.actuator_forcerange[2 * a + 1] = 1e3;
      }
      this.floor = id('mjOBJ_GEOM', 'floor');
      m.geom_conaffinity[this.floor] |= 2;
      const jdof = (name) => m.jnt_dofadr[id('mjOBJ_JOINT', name)];
      for (const l of LEGS) m.dof_damping[jdof(`${l}_wheel_joint`)] = this.cfg.wheel_damping;
      this.ngain = m.actuator_gainprm.length / m.nu; this.nbias = m.actuator_biasprm.length / m.nu;
      this.m0 = {};
      for (const f of MODEL_FIELDS) this.m0[f] = m[f].slice();
      this.d = new mj.MjData(m);
      this.qadr = Int32Array.from(JOINTS, (j) => m.jnt_qposadr[id('mjOBJ_JOINT', j + '_joint')]);
      this.vadr = Int32Array.from(JOINTS, (j) => jdof(j + '_joint'));
      this.act = Int32Array.from(JOINTS, (j) => id('mjOBJ_ACTUATOR', j));
      this.part = JOINTS.map((j) => j.split('_')[1]);
      this.kp = Float64Array.from(this.part.slice(0, 12), (p) => S.kp[p]);
      this.kd = Float64Array.from(this.part.slice(0, 12), (p) => S.kd[p]);
      this.lim = Float64Array.from(this.part.slice(0, 12), (p) => this.cfg.lim[p]);
      this.base = id('mjOBJ_BODY', 'base_link');
      const gb = m.geom_bodyid, ct = m.geom_contype, ca = m.geom_conaffinity;
      this.baseGeoms = new Set();
      for (let g = 0; g < m.ngeom; g++) if (gb[g] === this.base && (ct[g] || ca[g])) this.baseGeoms.add(g);
      this.body = {}; this.colliders = {}; this.stubGid = {};
      for (const l of LEGS) for (const p of PARTS) {
        const k = l + '_' + p, b = id('mjOBJ_BODY', `${l}_${p}_link`);
        this.body[k] = b;
        const gs = [];
        for (let g = 0; g < m.ngeom; g++) {
          if (gb[g] !== b || !(ct[g] || ca[g])) continue;
          if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM.value, g).startsWith('stub_')) continue;
          gs.push(g);
        }
        this.colliders[k] = gs;
      }
      this.stubs = C.stubs;
      for (const k of Object.keys(this.stubs)) this.stubGid[k] = id('mjOBJ_GEOM', 'stub_' + k);
      this.wheelIds = this.act.subarray(12);
      this.legBodies = {};
      for (const l of LEGS) this.legBodies[l] = PARTS.map((p) => this.body[l + '_' + p]);
      this.forceBuf = new mj.DoubleBuffer(6);
      this.restore(true);
    }

    // ---------------------------------------------------------------- episode state
    restore(randomize = true) {
      const m = this.m, d = this.d, rng = this.rng;
      for (const f of MODEL_FIELDS) m[f].set(this.m0[f]);
      this.gain = new Float64Array(16).fill(1); this.online = new Float32Array(16).fill(1);
      this.lost = new Uint8Array(16); this.finalPacket = new Uint8Array(16); this.removed = new Uint8Array(16);
      this.hold = new Uint8Array(16); this.holdVal = new Float32Array(16);
      this.pending = [];
      this.announce = rng.integers(this.announceRng[0], this.announceRng[1] + 1);
      this.lag = rng.integers(1, 7); this.lagPhase = rng.integers(0, 4000); this.sub = 0;
      this.queue = []; this.prevQ = null; this.prevDq = null;
      this.faults = []; this.fallen = null; this.t = 0.0;
      this.hidden = new Set(); this.cutStubs = {};
      this.setWheelGains();
      this.mj.mj_resetData(m, d);
      const qpos = d.qpos;
      qpos[0] = 0.0; qpos[1] = 0.0; qpos[2] = this.initZ + (randomize ? rng.uniform(0.0, 0.02) : 0.01);
      let yaw = randomize ? rng.uniform(-3.14, 3.14) : 0.0;
      if (!this.applyYaw) yaw = 0.0;
      qpos[3] = Math.cos(yaw / 2); qpos[4] = 0.0; qpos[5] = 0.0; qpos[6] = Math.sin(yaw / 2);
      for (let k = 0; k < 16; k++) qpos[this.qadr[k]] = this.pose0[k] + (randomize ? rng.uniform(-0.05, 0.05) : 0.0);
      this.mj.mj_forward(m, d);
      this.runner.reset();
      this.lastLegT = this.pose0.slice(0, 12); this.lastWheelT = new Float32Array(4);
    }

    setWheelGains() {
      const m = this.m, kv = this.cfg.wheel_kv, frc = this.cfg.wheel_frc;
      const gp = m.actuator_gainprm, bp = m.actuator_biasprm, fr = m.actuator_forcerange;
      for (let w = 0; w < 4; w++) {
        const a = this.wheelIds[w], g = kv * this.gain[12 + w];
        gp[a * this.ngain] = g; bp[a * this.nbias + 2] = -g;
        fr[2 * a] = -frc; fr[2 * a + 1] = frc;
      }
    }

    robotState(cmd) {
      const d = this.d, qpos = d.qpos, qvel = d.qvel;
      const qNow = new Float32Array(16), dqNow = new Float32Array(16);
      for (let k = 0; k < 16; k++) { qNow[k] = qpos[this.qadr[k]]; dqNow[k] = qvel[this.vadr[k]]; }
      let q, dq;
      if (this.packetDelay) {
        if (this.prevQ === null) { q = qNow.slice(); dq = dqNow.slice(); } else { q = this.prevQ.slice(); dq = this.prevDq.slice(); }
        this.prevQ = qNow.slice(); this.prevDq = dqNow.slice();
      } else { q = qNow; dq = dqNow; }
      const valid = new Uint8Array(16);
      for (let k = 0; k < 16; k++) valid[k] = (!this.lost[k] || this.finalPacket[k]) ? 1 : 0;
      this.finalPacket.fill(0);
      if (this.poison) for (let k = 0; k < 16; k++) if (!valid[k]) { q[k] = NaN; dq[k] = NaN; }
      const R = d.xmat, b9 = this.base * 9;
      return {
        gyro: Float32Array.from([qvel[3], qvel[4], qvel[5]]),
        gravity: Float32Array.from([-R[b9 + 6], -R[b9 + 7], -R[b9 + 8]]),
        q, dq, command: Float32Array.from(cmd), online: this.online.slice(), valid,
      };
    }

    // ---------------------------------------------------------------- faults (training semantics)
    _lose(j) {
      if (this.lost[j]) return;
      this.lost[j] = 1; this.finalPacket[j] = 1;
      if (this.announce <= 0) this.online[j] = 0.0; else this.pending.push([j, this.announce]);
    }
    _removeBody(leg, part) {
      const m = this.m, b = this.body[leg + '_' + part];
      m.body_mass[b] = 1e-5; m.body_inertia[3 * b] = 1e-9; m.body_inertia[3 * b + 1] = 1e-9; m.body_inertia[3 * b + 2] = 1e-9;
      for (const g of this.colliders[leg + '_' + part]) { m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0; }
      const j = JIDX[leg + '_' + part];
      this.gain[j] = 0.0; this.removed[j] = 1;
      this._lose(j);
    }
    _hide(leg, part) { this.hidden.add(leg + '_' + part); }
    trunc(leg, level) {
      for (const p of PARTS.slice(4 - level)) {
        if (!this.removed[JIDX[leg + '_' + p]]) { this._removeBody(leg, p); this._hide(leg, p); }
      }
      this.setWheelGains();
    }
    limp(leg, parts) {
      for (const p of parts) { const j = JIDX[leg + '_' + p]; if (!this.removed[j]) this.gain[j] = 0.0; }
      this.setWheelGains();
    }
    unpower(leg, parts) {
      const m = this.m;
      for (const p of parts) {
        const j = JIDX[leg + '_' + p];
        if (this.removed[j]) continue;
        this.gain[j] = 0.0;
        this._lose(j);
        if (p !== 'wheel') {
          m.dof_frictionloss[this.vadr[j]] = this.rng.uniform(0.05, 0.5);
          m.dof_damping[this.vadr[j]] = this.rng.uniform(0.0, 0.1);
        }
      }
      this.setWheelGains();
    }
    outage(leg, start, mode) {
      const parts = PARTS.slice(PARTS.indexOf(start));
      if (mode === 'unpowered') return this.unpower(leg, parts);
      for (const p of parts) {
        const j = JIDX[leg + '_' + p];
        if (this.removed[j]) continue;
        if (mode === 'hold_target') { this.hold[j] = 1; this.holdVal[j] = j < 12 ? this.lastLegT[j] : this.lastWheelT[j - 12]; }
        this._lose(j);
      }
    }
    cut(leg, part, f) {
      const m = this.m, k = PARTS.indexOf(part);
      for (const p of PARTS.slice(k + 1)) {
        if (!this.removed[JIDX[leg + '_' + p]]) this._removeBody(leg, p);
        this._hide(leg, p);
      }
      for (const p of ['steer', 'wheel']) this.gain[JIDX[leg + '_' + p]] = 0.0;
      const b = this.body[leg + '_' + part], ms = 0.5 + 0.5 * f;
      m.body_mass[b] *= ms;
      const fi = ms * Math.max(f * f, 0.1);
      for (let i = 0; i < 3; i++) m.body_inertia[3 * b + i] *= fi;
      for (const g of this.colliders[leg + '_' + part]) { m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0; }
      this._hide(leg, part);
      const s = this.stubs[leg + '_' + part], g = this.stubGid[leg + '_' + part];
      for (let i = 0; i < 3; i++) m.geom_pos[3 * g + i] = s.prox[i] + 0.5 * f * s.span[i];
      m.geom_size[3 * g + s.sk] = s.size[s.sk] * f;
      m.geom_contype[g] = 2; m.geom_conaffinity[g] = 0;
      m.geom_group[g] = 0;
      this.cutStubs[leg + '_' + part] = f;
      this.setWheelGains();
    }

    /** Fault grammar of sim_core.apply_scenario; returns the applied items; throws on a malformed string. */
    applyScenario(text, defaultCut = 0.55) {
      const done = [];
      for (let item of text.split(';').map((s) => s.trim()).filter((s) => s)) {
        if (item === 'none') continue;
        const c = item.indexOf(':');
        if (c < 0) throw new Error('malformed fault: ' + item);
        const kind = item.slice(0, c); let target = item.slice(c + 1);
        if (kind === 'trunc') {
          for (const pair of target.split(',')) {
            const [leg, lev] = pair.split('=');
            const n = parseInt(lev, 10);
            if (!(n >= 1 && n <= 4) || String(n) !== lev.trim()) throw new Error('trunc level must be 1..4: ' + item);
            for (const l of (leg === 'ALL' ? LEGS : [leg])) this.trunc(Sim._leg(l), n);
          }
        } else if (kind === 'limp' || kind === 'unpower') {
          const fn = (kind === 'limp' ? this.limp : this.unpower).bind(this);
          if (target.includes('.')) {
            const i = target.indexOf('.');
            fn(Sim._leg(target.slice(0, i)), target.slice(i + 1).split('+').map(Sim._part));
          } else {
            for (const leg of target.split('+')) fn(Sim._leg(leg), PARTS);
          }
        } else if (kind === 'cut') {
          let frac = defaultCut;
          if (target.includes('@')) { const [t, fs] = target.split('@'); target = t; frac = parseFloat(fs); }
          const [leg, part] = target.split('.');
          if (!(part === 'thigh' || part === 'calf') || !(frac > 0.0 && frac <= 1.0)) throw new Error('cut needs thigh/calf and 0<frac<=1: ' + item);
          this.cut(Sim._leg(leg), part, frac);
          item = `cut:${leg}.${part}@${frac.toFixed(2)}`;
        } else if (kind === 'outage') {
          const i = target.indexOf('.');
          const legsS = target.slice(0, i), [start, mode] = target.slice(i + 1).split('=');
          if (!OUTAGE_MODES.includes(mode)) throw new Error('outage mode must be one of ' + OUTAGE_MODES + ': ' + item);
          for (const leg of legsS.split('+')) this.outage(Sim._leg(leg), Sim._part(start), mode);
        } else {
          throw new Error('unknown fault kind: ' + item);
        }
        done.push(item);
      }
      this.faults.push(...done);
      return done;
    }
    static _leg(s) { if (!LEGS.includes(s)) throw new Error('leg must be one of ' + LEGS + ': ' + s); return s; }
    static _part(s) { if (!PARTS.includes(s)) throw new Error('part must be one of ' + PARTS + ': ' + s); return s; }

    motorStates() {
      const out = [];
      for (let j = 0; j < 16; j++) {
        const st = this.removed[j] ? 'removed' : this.hold[j] ? 'hold' : this.gain[j] === 0 ? 'zero_torque' : 'ok';
        out.push({ j: JOINTS[j], state: st, online: this.online[j] ? 1 : 0, packet: this.lost[j] ? 0 : 1 });
      }
      return out;
    }

    // ---------------------------------------------------------------- stepping
    controlTick() {
      const keep = [];
      for (const [j, n0] of this.pending) {
        const n = n0 - 1;
        if (n <= 0) this.online[j] = 0.0; else keep.push([j, n]);
      }
      this.pending = keep;
    }

    /** One 20 ms control step: announce tick -> packet state -> policy -> 4 physics substeps. */
    step(cmd) {
      this.controlTick();
      const s = this.robotState(cmd);
      if (this.heading) {   // = sim_node._robot_state_hh: after this tick's packet state / online flags, before the observation
        const xq = this.d.xquat, b4 = this.base * 4;
        const hh = this.heading.step(s.command, [xq[b4], xq[b4 + 1], xq[b4 + 2], xq[b4 + 3]], s.online, s.gravity, s.gyro);
        if (hh.applied) s.command = Float32Array.from([s.command[0], s.command[1], hh.wzEff]);
        this.hh = hh;
      }
      const r = this.runner;
      const f = r.frame(s);
      if (this.obsNoise) {
        for (const name of Object.keys(this.noise)) {
          const hw = this.noise[name], sc = this.noiseScale[name] !== undefined ? this.noiseScale[name] : 1.0, v = f[name];
          const u = this.rng.uniformArray(-hw, hw, v.length);
          for (let i = 0; i < v.length; i++) v[i] = v[i] + u[i] * sc;   // Float32Array store = astype(float32)
        }
      }
      const obs = r.stack(f);
      const a = this.policy.forward(obs);
      r.recordAction(a);
      const legT = r.lastLegTarget.slice(), wheelT = r.lastWheelTarget.slice();
      this.lastLegT = legT.slice(); this.lastWheelT = wheelT.slice();
      for (let j = 0; j < 12; j++) if (this.hold[j]) legT[j] = this.holdVal[j];
      for (let w = 0; w < 4; w++) if (this.hold[12 + w]) wheelT[w] = this.holdVal[12 + w];
      const fell = this.physics(legT, wheelT);
      this.t += this.dtCtrl;
      if (this.fallen === null && (fell || this.tiltDeg() > 85.0)) this.fallen = [Math.round(this.t * 100) / 100, fell ? 'base_contact' : 'tilt>85'];
      this.lastState = s; this.lastAction = a;
      return s;
    }

    physics(legT, wheelT) {
      const m = this.m, d = this.d, cfg = this.cfg, mj = this.mj;
      let ctrl = d.ctrl;
      for (let w = 0; w < 4; w++) ctrl[this.wheelIds[w]] = Math.min(Math.max(wheelT[w], -35.0), 35.0);
      const legDc = cfg.leg_vmax !== undefined && cfg.leg_vmax !== null;
      const stall = cfg.leg_stall_factor !== undefined ? +cfg.leg_stall_factor : 2.0;
      const vmax = legDc ? +cfg.leg_vmax : 0;
      const wvmax = cfg.wheel_vmax !== undefined ? +cfg.wheel_vmax : 35.0;
      let fell = false;
      for (let it = 0; it < this.nsub; it++) {
        this.sub += 1;
        if ((this.sub + this.lagPhase) % 4000 === 0) this.lag = this.rng.integers(1, 7);
        this.queue.push(legT);
        if (this.queue.length > 8) this.queue.shift();
        const qt = this.queue[Math.max(0, this.queue.length - 1 - this.lag)];
        const qpos = d.qpos, qvel = d.qvel; ctrl = d.ctrl;
        for (let k = 0; k < 12; k++) {
          const q = qpos[this.qadr[k]], dq = qvel[this.vadr[k]];
          const u = this.kp[k] * (qt[k] - q) - this.kd[k] * dq;
          let lo, hi;
          if (legDc) {
            const sat = this.lim[k] * stall;
            lo = Math.max(sat * (-1.0 - dq / vmax), -this.lim[k]); hi = Math.min(sat * (1.0 - dq / vmax), this.lim[k]);
          } else { lo = -this.lim[k]; hi = this.lim[k]; }
          ctrl[this.act[k]] = Math.min(Math.max(u, lo), hi) * this.gain[k];
        }
        if (cfg.wheel_dc) {
          const fr = m.actuator_forcerange;
          for (let w = 0; w < 4; w++) {
            const wv = qvel[this.vadr[12 + w]], a = this.wheelIds[w];
            fr[2 * a] = Math.max(cfg.wheel_sat * (-1.0 - wv / wvmax), -cfg.wheel_frc);
            fr[2 * a + 1] = Math.min(cfg.wheel_sat * (1.0 - wv / wvmax), cfg.wheel_frc);
          }
        }
        mj.mj_step(m, d);
        if (this.baseContact()) fell = true;
      }
      return fell;
    }

    baseContact() {
      const d = this.d, n = d.ncon;
      if (n === 0) return false;
      const cv = d.contact;
      let hit = false;
      try {
        for (let i = 0; i < n && !hit; i++) {
          const c = cv.get(i); const g1 = c.geom1, g2 = c.geom2; c.delete();
          if ((g1 === this.floor && this.baseGeoms.has(g2)) || (g2 === this.floor && this.baseGeoms.has(g1))) {
            this.mj.mj_contactForce(this.m, d, i, this.forceBuf);
            const f = this.forceBuf.GetView ? this.forceBuf.GetView() : this.forceBuf.getView();
            if (Math.sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) > 1.0) hit = true;
          }
        }
      } finally { cv.delete(); }
      return hit;
    }

    tiltDeg() {
      const R = this.d.xmat, b9 = this.base * 9;
      return Math.acos(Math.max(-1.0, Math.min(1.0, R[b9 + 8]))) * 180 / Math.PI;
    }

    headingVxWz() {
      const d = this.d, R = d.xmat, b9 = this.base * 9, qv = d.qvel;
      let f = [R[b9 + 0], R[b9 + 3], R[b9 + 6]];
      if (Math.abs(f[2]) > 0.85) f = f[2] > 0 ? [-R[b9 + 2], -R[b9 + 5], -R[b9 + 8]] : [R[b9 + 2], R[b9 + 5], R[b9 + 8]];
      f[2] = 0.0; const nrm = Math.max(Math.hypot(f[0], f[1], f[2]), 1e-6); f[0] /= nrm; f[1] /= nrm;
      const wz = R[b9 + 6] * qv[3] + R[b9 + 7] * qv[4] + R[b9 + 8] * qv[5];
      return [qv[0] * f[0] + qv[1] * f[1], wz];
    }

    /** Render data: [x y z qw qx qy qz] for every body (index 0 = world). */
    bodyPoses(out) {
      const nb = this.m.nbody, xp = this.d.xpos, xq = this.d.xquat;
      const o = out && out.length === nb * 7 ? out : new Float64Array(nb * 7);
      for (let b = 0; b < nb; b++) { for (let i = 0; i < 3; i++) o[7 * b + i] = xp[3 * b + i]; for (let i = 0; i < 4; i++) o[7 * b + 3 + i] = xq[4 * b + i]; }
      return o;
    }
    bodyNames() {
      const out = [];
      for (let b = 0; b < this.m.nbody; b++) out.push(this.mj.mj_id2name(this.m, this.mj.mjtObj.mjOBJ_BODY.value, b));
      return out;
    }
  }

  return { LEGS, PARTS, JOINTS, JIDX, OUTAGE_MODES, Rng, ReplayRng, Policy, Runner, Sim, HeadingHold, headingHoldConfig, yawFromQuat, wrapAngle };
});
