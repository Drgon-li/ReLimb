/* Simulation host: owns one ReLimbCore.Sim and answers small RPC calls (init / reset / fault / schedule / options / advance).
   Runs inside sim_worker.js (Web Worker) or, as a fallback, on the page's main thread.  Needs loadMujoco (vendor/mujoco_classic.js)
   and ReLimbCore (relimb_core.js) as globals.
   Defaults = the user's local sim2sim launch (rebal_sim2sim/launch/sim.launch.py): obs_noise false, heading_hold true, heading_k 1.0,
   allow_inplace_turn false, seed 0; random start pose (incl. yaw) on every reset with the continuing generator, as sim_node. */
(function (root) {
  'use strict';
  const STATE_CODE = { ok: 0, zero_torque: 1, hold: 2, removed: 3 };

  class Host {
    static async create(init) {
      const mj = await root.loadMujoco({ wasmBinary: init.wasm, print: () => {}, printErr: () => {} });
      const R = root.ReLimbCore;
      const C = init.constants, LD = C.launch_defaults || {};
      const o = Object.assign({ obsNoise: !!LD.obs_noise, headingHold: LD.heading_hold !== false, headingK: LD.heading_k || 1.0, seed: LD.seed || 0 }, init.options || {});
      const policy = new R.Policy(init.policyManifest, init.policyBin);
      const sim = new R.Sim(mj, C, init.xml, policy, { rng: new R.Rng(o.seed >>> 0), obsNoise: o.obsNoise, poison: true, applyYaw: true });
      const host = new Host(R, mj, sim, C);
      host.setOptions({ obsNoise: o.obsNoise, headingHold: o.headingHold, headingK: o.headingK });
      if (init.ref) host.reset({ randomize: false, faults: init.ref.faults || null });
      return host;
    }
    constructor(R, mj, sim, C) {
      this.R = R; this.mj = mj; this.sim = sim; this.C = C; this.schedule = []; this.applied = []; this.stepMs = 0;
      this.yawTrained = C.yaw_trained !== false;
      this.heading = new R.HeadingHold({ enabled: true, k: 1.0, dt: sim.dtCtrl });
      sim.heading = this.heading;
    }

    /** obsNoise: training observation noise; headingHold: outer loop on (false = shadow, as heading_hold:=false); forced shadow if the
        policy never saw a yaw command (sim_node). */
    setOptions(a) {
      if (a.obsNoise !== undefined) this.sim.obsNoise = !!a.obsNoise;
      if (a.headingK !== undefined) this.heading.cfg.k = +a.headingK;
      if (a.headingHold !== undefined) this.heading.cfg.enabled = !!a.headingHold && this.yawTrained;
      return this.options();
    }
    options() { return { obsNoise: this.sim.obsNoise, headingHold: this.heading.cfg.enabled, headingK: this.heading.cfg.k, yawTrained: this.yawTrained }; }

    info() {
      const s = this.sim, m = s.m, stubs = {};
      for (const k of Object.keys(s.stubs)) {
        const g = s.stubGid[k];
        stubs[k] = { body: m.geom_bodyid[g], type: s.stubs[k].type, sk: s.stubs[k].sk, size: s.stubs[k].size, pos: s.stubs[k].pos, quat: s.stubs[k].quat };
      }
      const bodies = {};
      for (const k of Object.keys(s.body)) bodies[k] = s.body[k];
      return { bodyNames: s.bodyNames(), nbody: m.nbody, base: s.base, joints: this.R.JOINTS, legs: this.R.LEGS, parts: this.R.PARTS, stubs, bodies,
        dt: s.dtCtrl, policy: s.policy.name, options: this.options(), snapshot: this.snapshot(true) };
    }

    /** = sim_node "reset": Sim.restore (continuing generator unless a seed is given) + heading.reset(); faults = initial fault text. */
    reset(a = {}) {
      const s = this.sim;
      if (a.seed !== undefined && a.seed !== null) s.rng = new this.R.Rng(a.seed >>> 0);
      s.restore(a.randomize !== false);
      this.heading.reset(); s.hh = null;
      this.schedule = []; this.applied = [];
      let error = null;
      if (a.faults) { try { this._apply(a.faults); } catch (e) { error = String(e.message || e); } }
      if (a.randomize === false && a.faults) this.mj.mj_forward(s.m, s.d);
      if (a.schedule) this.schedule = a.schedule.slice().sort((x, y) => x.t - y.t);
      const snap = this.snapshot(true);
      snap.error = error;
      return snap;
    }

    _apply(text) {
      const done = this.sim.applyScenario(text);
      if (done.length) this.applied.push({ t: this.sim.t, faults: done });
      return done;
    }

    fault(a) {
      try { const done = this._apply(a.text); return { ok: true, done, snapshot: this.snapshot(true) }; }
      catch (e) { return { ok: false, error: String(e.message || e), snapshot: this.snapshot(true) }; }
    }

    setSchedule(a) { this.schedule = (a.schedule || []).slice().sort((x, y) => x.t - y.t); return { ok: true }; }

    /** n control steps with the same command; returns the pose of every step (for interpolation) and the final state. */
    advance(a) {
      const s = this.sim, n = Math.max(0, Math.min(a.n | 0, 20)), frames = [];
      const clock = typeof performance !== 'undefined' ? performance : Date;
      const t0 = clock.now();
      for (let i = 0; i < n; i++) {
        while (this.schedule.length && this.schedule[0].t <= s.t + 1e-9) {
          const ev = this.schedule.shift();
          try { this._apply(ev.fault); } catch (e) { this.applied.push({ t: s.t, error: String(e.message || e) }); }
        }
        s.step(a.cmd);
        frames.push({ t: s.t, poses: s.bodyPoses() });
      }
      if (n) this.stepMs = (clock.now() - t0) / n;
      const snap = this.snapshot(false);
      snap.frames = frames;
      return snap;
    }

    snapshot(withPoses) {
      const s = this.sim, [vx, wz] = s.headingVxWz();
      const ms = s.motorStates();
      const cut = {};
      for (const k of Object.keys(s.cutStubs)) {
        const g = s.stubGid[k], m = s.m;
        cut[k] = { pos: [m.geom_pos[3 * g], m.geom_pos[3 * g + 1], m.geom_pos[3 * g + 2]], size: [m.geom_size[3 * g], m.geom_size[3 * g + 1], m.geom_size[3 * g + 2]] };
      }
      const applied = this.applied; this.applied = [];
      const hh = s.hh ? { applied: s.hh.applied, active: s.hh.active, eligible: s.hh.eligible, corr: s.hh.corr, err: s.hh.err, pause: s.hh.pause, signFault: s.hh.signFault } : null;
      return {
        t: s.t, poses: withPoses ? s.bodyPoses() : null, vx, wz, tilt: s.tiltDeg(), fallen: s.fallen, faults: s.faults.slice(),
        motor: ms.map((x) => STATE_CODE[x.state]), online: ms.map((x) => x.online), hidden: Array.from(s.hidden), cut,
        applied, pending: this.schedule.map((e) => ({ t: e.t, fault: e.fault, label: e.label })), stepMs: this.stepMs, hh, options: this.options(),
      };
    }
  }

  /** Worker side of the RPC: {id, op, args} -> {id, ok, result | error} */
  function bindWorker(scope) {
    let host = null;
    scope.onmessage = async (ev) => {
      const { id, op, args } = ev.data || {};
      try {
        let result;
        if (op === 'init') { host = await Host.create(args); result = host.info(); }
        else if (!host) throw new Error('not initialised');
        else if (op === 'reset') result = host.reset(args);
        else if (op === 'fault') result = host.fault(args);
        else if (op === 'schedule') result = host.setSchedule(args);
        else if (op === 'options') result = host.setOptions(args);
        else if (op === 'advance') result = host.advance(args);
        else throw new Error('unknown op ' + op);
        scope.postMessage({ id, ok: true, result });
      } catch (e) {
        scope.postMessage({ id, ok: false, error: String((e && e.stack) || e) });
      }
    };
  }

  root.ReLimbHost = { Host, bindWorker, STATE_CODE };
})(typeof self !== 'undefined' ? self : globalThis);
