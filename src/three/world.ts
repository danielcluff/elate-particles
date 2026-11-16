// ParticleWorld: the three.js runtime. Register effect documents, spawn
// instances (pooled), call update(dt) once per frame and add `world.object`
// to the scene. Each emitter of each registered effect is one draw call no
// matter how many instances are alive.

import * as THREE from "three/webgpu";
import { uniform } from "three/tsl";
import type { DrawRendererDoc, EffectDoc, MeshRendererDoc } from "../core/types";
import { compileEffect, type EffectTemplate } from "../sim/compile";
import { EffectSim } from "../sim/effect";
import type { EmitterTemplate } from "../sim/compile";
import { InstanceBatch, ParticleBatch, RibbonBatch, type SortView } from "./batch";
import { createBuiltinMesh } from "./geometries";
import { SortGroup } from "./sort-group";
import { GpuPoolSet, gpuPartners, gpuSupport, type GpuDraw, type GpuEmitter } from "./gpu/emitter";
import { GpuSortGroup } from "./gpu/group";
import { LIGHT_RECORD, lightBucket } from "./gpu/lights";
import { ParticleLights, lightSource, offerParticleLight, type LightSource } from "./lights";
import type { EmitterSim } from "../sim/emitter";

/** An effect instance's GPU lanes: in its effect's shared pools, and in its own pools for local-space emitters. */
interface GpuAttachment {
  /** Every lane of the instance (shared and local). */
  lanes: GpuEmitter[];
  shared: GpuPoolSet | null;
  /** The lanes acquired from `shared`, as it returned them (release takes the same list back). */
  sharedLanes: GpuEmitter[];
  local: GpuPoolSet | null;
}

/** Initial lanes of an effect's shared GPU pools (they double as instances arrive). */
const GPU_INITIAL_LANES = 4;
import { createLutTexture, type MaterialOptions, type ParticleMaterialContext, type ParticleShader } from "./materials/common";
import { createMeshMaterial } from "./materials/mesh";
import { createRibbonMaterial } from "./materials/ribbon";
import { createSpriteMaterial } from "./materials/sprite";

interface XYZ {
  x: number;
  y: number;
  z: number;
}
interface XYZW extends XYZ {
  w: number;
}

export interface ParticleWorldOptions {
  /** Resolves renderer texture references (URLs or host asset ids). Defaults to a cached TextureLoader. */
  loadTexture?: (url: string) => THREE.Texture;
  /** Customise sprite materials (e.g. plug in a tsl-graph shader). Called once per emitter material. */
  materialHook?: (ctx: ParticleMaterialContext) => void;
  /**
   * Resolves shader graphs for sprite renderers with `material: { kind: "graph", shaderId }`
   * (e.g. tsl-graph's createParticleShader). Return undefined for unknown ids: those
   * sprites keep their own look. After a shader changes, call invalidateShader(id).
   */
  shaders?: (shaderId: string) => ParticleShader | undefined;
  /** Named geometries for mesh renderers (also see registerGeometry). Built-in primitives need no registration. */
  geometries?: Record<string, THREE.BufferGeometry>;
  /** Larger frame deltas are clamped to this (seconds). Default 0.1. */
  maxDelta?: number;
  /**
   * Soft limit on simulated particles. Spawning of non-essential effects is
   * scaled so the predicted steady population (spawn rate × lifetime) fits the
   * budget; essential effects and emitters with lod.scaleSpawn = false count
   * as fixed load.
   */
  budget?: { maxParticles: number };
  /** 0..1 global detail level (spawn multiplier; emitters with lod.minQuality above it are skipped). Default 1. */
  quality?: number;
  /** Skip drawing instances outside the camera frustum (needs a camera in update). Default true. */
  frustumCulling?: boolean;
  /**
   * Per-particle lights (light renderers): a fixed pool of `max` PointLights,
   * added to `object` and shared by every effect. Off by default: every light
   * in the scene costs every lit material per-fragment work, even at intensity
   * 0, and changing the count recompiles them, so the pool is sized once.
   */
  lights?: { max: number };
  /**
   * The WebGPU renderer, needed for emitters with `sim: "gpu"` (compute
   * dispatch). Without it, or on the WebGL fallback, they run on the CPU.
   */
  renderer?: THREE.WebGPURenderer;
  /** Suppress console warnings (the worker's mirror world: the main thread already reports them). */
  silent?: boolean;
}

export interface SpawnOptions {
  position?: XYZ;
  rotation?: XYZW;
  scale?: number;
  params?: Record<string, number>;
  /** Return the instance to the pool as soon as it finishes. Default true (fire-and-forget). */
  autoRelease?: boolean;
  /** Don't start playing yet. */
  paused?: boolean;
  seed?: number;
}

export interface ParticleWorldStats {
  effects: number;
  instances: number;
  /** Particles simulated this frame. */
  particles: number;
  /** Particles actually drawn (after distance and frustum culling). */
  drawnParticles: number;
  drawCalls: number;
  /** Instances not drawn this frame: distance-culled, paused off-screen or outside the frustum. */
  culledInstances: number;
  /** Current budget multiplier on non-essential spawning (1 = unconstrained). */
  budgetScale: number;
  /** Spawns refused this frame by maxInstances or distance culling. */
  rejectedSpawns: number;
  /** Pool lights lit this frame by light renderers. */
  lights: number;
}

interface Registered {
  template: EffectTemplate;
  /** Per emitter index: its light renderers (offered to the light pool each frame). */
  lights: LightSource[][];
  /** Every batch (begin/end/dispose). */
  batches: InstanceBatch[];
  /** Per emitter index: one target per enabled renderer (its own batch, or a sort group's batch + member index). */
  emitterBatches: { batch: InstanceBatch; member: number }[][];
  /** Per emitter index: its renderers when it runs on the GPU, else null. */
  gpuDraws: (GpuDraw[] | null)[];
  /**
   * GPU emitters batched across instances (one shared pool set), and those in
   * a pool set per instance: sub-emitter groups with a local-space emitter,
   * whose meshes follow the instance.
   */
  gpuShared: number[];
  gpuLocal: number[];
  gpuPools: GpuPoolSet | null;
  materials: THREE.Material[];
  luts: THREE.Texture[];
  pool: EffectSim[];
  /** Live handles in spawn order (maxInstances / killOldest). */
  live: ParticleEffect[];
  /** Any emitter loops: culling pauses it instead of letting it finish. */
  looping: boolean;
}

/**
 * Handle to a spawned effect. Handles are never reused: after release() (or
 * auto-release when finished) every method is a no-op and `alive` is false,
 * so holding on to a stale handle is harmless.
 */
export class ParticleEffect {
  readonly effectId: string;
  autoRelease: boolean;
  /** Called once when the effect finishes (all particles dead after stop or a one-shot ends). */
  onFinished: (() => void) | null = null;
  #sim: EffectSim | null;
  #world: ParticleWorld;
  /** True when spawn() refused this effect (maxInstances, or a one-shot beyond cullDistance). */
  readonly rejected: boolean;
  /** @internal culling state, maintained by the world */
  _culled = false;
  /** @internal */
  _visible = true;

  /** @internal */
  constructor(world: ParticleWorld, effectId: string, sim: EffectSim | null, autoRelease: boolean) {
    this.#world = world;
    this.effectId = effectId;
    this.#sim = sim;
    this.autoRelease = autoRelease;
    this.rejected = !sim;
  }

  /** Not drawn last frame (distance-culled, paused off-screen or outside the frustum). */
  get culled(): boolean {
    return this._culled;
  }

  /** The underlying simulation (null once released). */
  get sim(): EffectSim | null {
    return this.#sim;
  }

  get alive(): boolean {
    return !!this.#sim?.alive;
  }

  get released(): boolean {
    return !this.#sim;
  }

  get particleCount(): number {
    return this.#sim?.particleCount ?? 0;
  }

  setTransform(position: XYZ, rotation?: XYZW, scale?: number): this {
    this.#sim?.setTransform(position, rotation, scale);
    return this;
  }

  setPosition(x: number, y: number, z: number): this {
    this.#sim?.setPosition(x, y, z);
    return this;
  }

  setVelocity(v: XYZ | null): this {
    this.#sim?.setVelocity(v);
    return this;
  }

  /** Carry live particles along with a moving body (EffectSim.setCarry); null stops it. */
  setCarry(v: XYZ | null): this {
    this.#sim?.setCarry(v);
    return this;
  }

  teleport(): this {
    this.#sim?.teleport();
    return this;
  }

  setParam(name: string, value: number): this {
    this.#sim?.setParam(name, value);
    return this;
  }

  play(): this {
    this.#sim?.play();
    return this;
  }

  /** Stop spawning and let live particles finish. */
  stop(): this {
    this.#sim?.stop();
    return this;
  }

  /** Remove every particle now. */
  clear(): this {
    this.#sim?.clear();
    return this;
  }

  /** Detach from the world immediately and recycle the simulation. */
  release(): void {
    if (!this.#sim) return;
    const sim = this.#sim;
    this.#sim = null;
    this.#world._release(this, sim);
  }

  /** @internal swap in a recompiled simulation (hot reload). */
  _swap(sim: EffectSim): void {
    this.#sim = sim;
  }
}

export class ParticleWorld {
  /** Add to the scene root (it must keep an identity transform). */
  readonly object = new THREE.Group();
  /** Seconds, shared by every particle material (flipbook fps, custom hooks). */
  readonly time = uniform(0);

  readonly #effects = new Map<string, Registered>();
  readonly #active: ParticleEffect[] = [];
  readonly #opts: ParticleWorldOptions;
  readonly #textures = new Map<string, THREE.Texture>();
  readonly #geometries = new Map<string, THREE.BufferGeometry>();
  #seed = 1;

  constructor(opts: ParticleWorldOptions = {}) {
    this.#opts = opts;
    this.object.name = "ParticleWorld";
    this.object.matrixAutoUpdate = false;
    this.#quality = Math.max(0, Math.min(1, opts.quality ?? 1));
    this.#budget = opts.budget?.maxParticles ?? null;
    for (const [name, g] of Object.entries(opts.geometries ?? {})) this.#geometries.set(name, g);
    const max = Math.floor(opts.lights?.max ?? 0);
    if (max > 0) {
      this.#lights = new ParticleLights(max);
      this.object.add(this.#lights.object);
    }
  }

  #lights: ParticleLights | null = null;
  #lightsWarned = false;

  /**
   * Makes a geometry available to mesh renderers by name (e.g. debris from a
   * GLB). Effects already using the name are rebuilt. The world keeps a
   * reference but never disposes it: the caller owns the geometry.
   */
  registerGeometry(name: string, geometry: THREE.BufferGeometry): void {
    this.#geometries.set(name, geometry);
    for (const reg of [...this.#effects.values()])
      if (reg.template.emitters.some((e) => e.renderers.some((r) => r.type === "mesh" && r.mesh === name))) this.register(reg.template.doc);
  }

  #meshGeometry(e: EmitterTemplate, r: MeshRendererDoc): () => THREE.BufferGeometry {
    const name = r.mesh;
    const registered = this.#geometries.get(name);
    if (registered) return () => registered.clone();
    if (createBuiltinMesh(name)) return () => createBuiltinMesh(name)!;
    this.#warn(`elate-particles: mesh "${name}" is not registered (emitter "${e.doc.name}"); drawing boxes until it is`);
    return () => createBuiltinMesh("box")!;
  }

  #materialOptions(): MaterialOptions {
    return { time: this.time, loadTexture: this.#loadTexture, hook: this.#opts.materialHook, shader: this.#resolveShader };
  }

  readonly #missingShaders = new Set<string>();
  #resolveShader = (id: string): ParticleShader | undefined => {
    const shader = this.#opts.shaders?.(id);
    if (!shader && !this.#missingShaders.has(id)) {
      this.#missingShaders.add(id);
      this.#warn(`elate-particles: shader graph "${id}" is not available (ParticleWorldOptions.shaders); those sprites keep their own look`);
    }
    return shader;
  };

  /**
   * Rebuilds the materials of every registered effect that uses shader graph
   * `id` (after it was edited). Live instances restart, as with register().
   */
  invalidateShader(id: string): void {
    this.#missingShaders.delete(id);
    for (const reg of [...this.#effects.values()]) {
      const doc = reg.template.doc;
      if (doc.emitters.some((e) => e.renderers.some((r) => r.type === "sprite" && r.material?.kind === "graph" && r.material.shaderId === id))) this.register(doc);
    }
  }

  #createBatch(e: EmitterTemplate, r: DrawRendererDoc, lut: THREE.DataTexture | null): { batch: InstanceBatch; material: THREE.Material } {
    const opts = this.#materialOptions();
    switch (r.type) {
      case "mesh": {
        const material = createMeshMaterial(e, r, lut, opts);
        return { material, batch: new ParticleBatch(e, r, material, this.#meshGeometry(e, r)) };
      }
      case "ribbon": {
        const material = createRibbonMaterial(e, r, lut, opts);
        return { material, batch: new RibbonBatch(e, r, material) };
      }
      default: {
        const material = createSpriteMaterial(e, r, lut, opts);
        return { material, batch: new ParticleBatch(e, r, material) };
      }
    }
  }

  /** Material only (GPU emitters bring their own geometry). Ribbons never get here: gpuSupport rejects them. */
  #createMaterial(e: EmitterTemplate, r: DrawRendererDoc, lut: THREE.DataTexture | null): THREE.Material {
    const opts = this.#materialOptions();
    if (r.type === "mesh") return createMeshMaterial(e, r, lut, opts);
    if (r.type === "ribbon") return createRibbonMaterial(e, r, lut, opts);
    return createSpriteMaterial(e, r, lut, opts);
  }

  #loadTexture = (url: string): THREE.Texture => {
    if (this.#opts.loadTexture) return this.#opts.loadTexture(url);
    let t = this.#textures.get(url);
    if (!t) {
      t = new THREE.TextureLoader().load(url);
      t.colorSpace = THREE.SRGBColorSpace;
      this.#textures.set(url, t);
    }
    return t;
  };

  /**
   * Compiles and registers an effect (or replaces it: live instances restart
   * with the new definition, which is what an editor wants on every change).
   */
  register(doc: EffectDoc): EffectTemplate {
    const template = compileEffect(doc);
    const old = this.#effects.get(doc.id);
    if (old) this.#disposeRegistered(old);
    for (const g of this.#groups.values()) g.removeEffect(doc.id);

    const reg: Registered = {
      template,
      batches: [],
      emitterBatches: [],
      lights: [],
      gpuDraws: [],
      gpuShared: [],
      gpuLocal: [],
      gpuPools: null,
      materials: [],
      luts: [],
      pool: [],
      live: old?.live ?? [],
      looping: template.emitters.some((e) => e.looping),
    };
    const onGpu = this.#gpuPlacement(template.emitters, doc);
    for (const e of template.emitters) {
      // one LUT per emitter, shared by its renderers
      const lut = createLutTexture(e);
      if (lut) reg.luts.push(lut);
      const list: { batch: InstanceBatch; member: number }[] = [];
      // light renderers draw nothing: they offer candidates to the world's light pool
      const lightDocs = e.renderers.flatMap((r) => (r.type === "light" ? [r] : []));
      reg.lights.push(lightDocs.map((r) => lightSource(e, r)));
      if (lightDocs.length && !this.#lights && !this.#lightsWarned) {
        this.#lightsWarned = true;
        this.#warn(`elate-particles: "${doc.name}" has light renderers but ParticleWorld has no light pool (options.lights.max); they light nothing`);
      }
      const drawDocs = e.renderers.filter((r): r is DrawRendererDoc => r.type !== "light");
      if (onGpu[e.index]) {
        // GPU emitters draw from their pools' meshes (one per renderer for every instance) with shared materials
        const draws: GpuDraw[] = drawDocs.map((r) => {
          const base = r.type === "mesh" ? this.#meshGeometry(e, r) : () => new THREE.PlaneGeometry(1, 1);
          if (r.type === "ribbon") {
            // ribbon materials read a pool's buffers: each pool builds its own from this factory
            const opts = this.#materialOptions();
            return { renderer: r, material: new THREE.MeshBasicNodeMaterial(), base, ribbon: (src) => createRibbonMaterial(e, r, lut, opts, src) };
          }
          if (r.type === "sprite" && r.sortGroup && r.blend !== "opaque" && !r.material) {
            const member = this.#group(r.sortGroup).add(doc.id, e, r);
            if (member !== null) return { renderer: r, material: new THREE.MeshBasicNodeMaterial(), base, group: { name: r.sortGroup, member } };
            this.#warn(`elate-particles: "${doc.name}" / ${e.doc.name} can't join sort group "${r.sortGroup}" (its texture differs from the group's); drawn on its own`);
          }
          return { renderer: r, material: this.#createMaterial(e, r, lut), base };
        });
        for (const d of draws) reg.materials.push(d.material);
        reg.gpuDraws.push(draws);
        reg.emitterBatches.push(list);
        continue;
      }
      reg.gpuDraws.push(null);
      for (const r of drawDocs) {
        if (r.type === "sprite" && r.sortGroup && r.blend !== "opaque" && !r.material) {
          const group = this.#group(r.sortGroup);
          const member = group.add(doc.id, e, r);
          if (member !== null) {
            list.push({ batch: group.batch, member });
            continue;
          }
          this.#warn(
            `elate-particles: "${doc.name}" / ${e.doc.name} can't join sort group "${r.sortGroup}" (its texture differs from the group's); drawn on its own`,
          );
        }
        const { batch, material } = this.#createBatch(e, r, lut);
        reg.materials.push(material);
        reg.batches.push(batch);
        list.push({ batch, member: 0 });
        this.object.add(batch.mesh);
      }
      reg.emitterBatches.push(list);
    }
    this.#splitGpu(reg, onGpu);
    this.#effects.set(doc.id, reg);

    if (old) {
      for (const h of this.#active) {
        if (h.effectId !== doc.id || !h.sim) continue;
        const prev = h.sim;
        const sim = new EffectSim(template, this.#seed++);
        const t = prev.transform;
        sim.setPosition(t.position[0], t.position[1], t.position[2]);
        sim.setRotation(t.rotation[0], t.rotation[1], t.rotation[2], t.rotation[3]);
        sim.transform.scale = t.scale;
        Object.assign(sim.params, prev.params);
        this.#attachGpu(reg, sim);
        if (prev.state !== "stopped") {
          sim.play();
          this.#teleportGpu(sim);
        }
        this.#disposeGpu(prev);
        h._swap(sim);
      }
    }
    return template;
  }

  has(id: string): boolean {
    return this.#effects.has(id);
  }

  template(id: string): EffectTemplate | undefined {
    return this.#effects.get(id)?.template;
  }

  /** Releases live instances of the effect and frees its GPU resources. */
  unregister(id: string): void {
    const reg = this.#effects.get(id);
    if (!reg) return;
    for (const h of [...this.#active]) if (h.effectId === id) h.release();
    this.#disposeRegistered(reg);
    for (const g of this.#groups.values()) g.removeEffect(id);
    this.#effects.delete(id);
  }

  /**
   * Spawns an effect by id (or document, registered on first use). May return
   * a `rejected` (inert) handle when scalability refuses the spawn: the effect
   * is at maxInstances with overflow "rejectNew", or it is a one-shot beyond its
   * cullDistance from the last camera.
   */
  spawn(effect: string | EffectDoc, opts: SpawnOptions = {}): ParticleEffect {
    const id = typeof effect === "string" ? effect : effect.id;
    if (typeof effect !== "string" && !this.#effects.has(id)) this.register(effect);
    const reg = this.#effects.get(id);
    if (!reg) throw new Error(`Particle effect "${id}" is not registered`);
    const sc = reg.template.doc.scalability;

    if (sc) {
      // one-shots that start out of range would never be seen
      if (sc.cullDistance && !reg.looping && this.#hasView && opts.position) {
        const v = this.#view;
        const p = opts.position;
        if ((p.x - v.px) ** 2 + (p.y - v.py) ** 2 + (p.z - v.pz) ** 2 > sc.cullDistance ** 2) return this.#reject(id);
      }
      if (sc.maxInstances && reg.live.length >= sc.maxInstances) {
        if ((sc.overflow ?? "rejectNew") === "rejectNew") return this.#reject(id);
        reg.live[0].release();
      }
    }

    const sim = reg.pool.pop() ?? new EffectSim(reg.template);
    this.#attachGpu(reg, sim);
    sim.setVelocity(null);
    sim.setCarry(null);
    sim.spawnScale = 1;
    sim.transform.scale = opts.scale ?? 1;
    Object.assign(sim.params, reg.template.paramDefaults, opts.params);
    if (opts.position) sim.setPosition(opts.position.x, opts.position.y, opts.position.z);
    else sim.setPosition(0, 0, 0);
    if (opts.rotation) sim.setRotation(opts.rotation.x, opts.rotation.y, opts.rotation.z, opts.rotation.w);
    else sim.setRotation(0, 0, 0, 1);
    for (const e of sim.emitters) e.lodActive = true;
    const seed = opts.seed ?? this.#seed++;
    if (opts.paused) sim.clear();
    else sim.play(seed);
    this.#teleportGpu(sim);

    const handle = new ParticleEffect(this, id, sim, opts.autoRelease ?? true);
    this.#active.push(handle);
    reg.live.push(handle);
    return handle;
  }

  #reject(id: string): ParticleEffect {
    this.#rejected++;
    return new ParticleEffect(this, id, null, true);
  }

  /** @internal called by ParticleEffect.release */
  _release(handle: ParticleEffect, sim: EffectSim): void {
    const i = this.#active.indexOf(handle);
    if (i >= 0) {
      this.#active[i] = this.#active[this.#active.length - 1];
      this.#active.pop();
    }
    sim.clear();
    const reg = this.#effects.get(handle.effectId);
    if (reg) {
      const j = reg.live.indexOf(handle);
      if (j >= 0) reg.live.splice(j, 1);
      // only recycle sims built from the current template (not ones orphaned by a re-register)
      if (sim.template === reg.template) reg.pool.push(sim);
    }
    // lanes go back to the pool set (cleared on its next dispatch); a respawn acquires new ones
    this.#disposeGpu(sim);
  }

  /** Global detail level 0..1 (see ParticleWorldOptions.quality). */
  get quality(): number {
    return this.#quality;
  }
  set quality(q: number) {
    this.#quality = Math.max(0, Math.min(1, q));
  }

  /** Soft particle budget (see ParticleWorldOptions.budget); null = unlimited. */
  get budget(): number | null {
    return this.#budget;
  }
  set budget(n: number | null) {
    this.#budget = n && n > 0 ? n : null;
    if (!this.#budget) this.#budgetScale = 1;
  }

  readonly #view: SortView = { px: 0, py: 0, pz: 0, fx: 0, fy: 0, fz: -1 };
  #hasView = false;
  #warnedNoCamera = false;
  readonly #frustum = new THREE.Frustum();
  readonly #projView = new THREE.Matrix4();
  readonly #box = new THREE.Box3();
  readonly #bounds = new Float32Array(6);
  #quality = 1;
  #budget: number | null = null;
  #budgetScale = 1;
  #rejected = 0;
  #frameStats = { particles: 0, drawn: 0, culled: 0, rejected: 0 };

  /**
   * Steps every live effect and fills the GPU buffers. Pass the camera that
   * will render the frame when any emitter uses `sort: "distance"`.
   */
  update(dt: number, camera?: THREE.Camera): void {
    dt = Math.min(dt, this.#opts.maxDelta ?? 0.1);
    if (dt <= 0) return;
    this.time.value += dt;

    // camera: view for sorting / distance LOD, frustum for culling
    let view: SortView | null = null;
    let frustum: THREE.Frustum | null = null;
    if (camera) {
      camera.updateMatrixWorld();
      const e = camera.matrixWorld.elements;
      const v = this.#view;
      const l = Math.sqrt(e[8] * e[8] + e[9] * e[9] + e[10] * e[10]) || 1;
      v.px = e[12];
      v.py = e[13];
      v.pz = e[14];
      v.fx = -e[8] / l;
      v.fy = -e[9] / l;
      v.fz = -e[10] / l;
      view = v;
      this.#hasView = true;
      if (this.#opts.frustumCulling !== false) {
        this.#projView.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
        frustum = this.#frustum.setFromProjectionMatrix(this.#projView, camera.coordinateSystem, camera.reversedDepth);
      }
    } else if (!this.#warnedNoCamera) {
      for (const reg of this.#effects.values())
        if (reg.template.emitters.some((em) => em.renderers.some((r) => r.sort === "distance" || (r.type === "sprite" && r.sortGroup)))) {
          this.#warn('elate-particles: an emitter uses sort: "distance" or a sortGroup but ParticleWorld.update() was called without a camera; it is drawn unsorted');
          this.#warnedNoCamera = true;
          break;
        }
    }

    const quality = this.#quality;
    const active = this.#active;
    let simulated = 0;
    let fixedLoad = 0;
    let scalableLoad = 0;
    for (let i = active.length - 1; i >= 0; i--) {
      const h = active[i];
      const sim = h.sim!;
      const reg = this.#effects.get(h.effectId)!;
      const sc = reg.template.doc.scalability;

      // distance LOD
      let dist = 0;
      if (view) {
        const p = sim.transform.position;
        dist = Math.sqrt((p[0] - view.px) ** 2 + (p[1] - view.py) ** 2 + (p[2] - view.pz) ** 2);
      }
      const farCulled = !!(view && sc?.cullDistance && dist > sc.cullDistance);
      h._culled = farCulled;
      const gpu = this.#gpuOf.get(sim);
      // (frustum visibility is last frame's: GPU bounds arrive late anyway)
      if (gpu) for (const g of gpu.lanes) g.begin(!farCulled && h._visible);
      // looping effects pause while out of range, or off-screen when asked to
      if (farCulled && reg.looping) continue;
      // paused, not culled: its frozen bounds are still frustum-tested below, so it resumes once in view
      if (sc?.pauseOffscreen && reg.looping && frustum && !h._visible && sim.particleCount > 0) {
        simulated += sim.particleCount;
        continue;
      }

      let lodScale = quality;
      if (farCulled) lodScale = 0;
      else if (view && sc?.lodDistance && dist > sc.lodDistance) {
        const far = sc.farSpawnScale ?? 0.25;
        const end = sc.cullDistance ?? sc.lodDistance * 2;
        const f = Math.min(1, (dist - sc.lodDistance) / Math.max(1e-6, end - sc.lodDistance));
        lodScale *= 1 + (far - 1) * f;
      }
      sim.spawnScale = lodScale * (sc?.essential ? 1 : this.#budgetScale);
      for (const em of sim.emitters) {
        const t = em.template;
        em.lodActive = quality >= t.minQuality && !(view && dist > t.maxDistance);
      }

      const wasAlive = sim.alive;
      sim.step(dt);
      if (gpu) for (const g of gpu.lanes) g.stage(sim, dt);
      simulated += sim.particleCount;
      // budget load: what this instance would hold at budget scale 1, or its actual count if exempt
      for (const em of sim.emitters) {
        if (sc?.essential || !em.template.scaleSpawn) fixedLoad += em.particleCount;
        else if (em.lodActive) scalableLoad += em.demand * em.lifeEstimate * lodScale;
      }
      if (wasAlive && !sim.alive) {
        h.onFinished?.();
        if (h.autoRelease && h.sim) h.release();
      }
    }

    // pack what is visible
    let culled = 0;
    let drawn = 0;
    const box = this.#box;
    const bb = this.#bounds;
    for (const reg of this.#effects.values()) for (const b of reg.batches) b.begin();
    for (const g of this.#groups.values()) g.batch.begin();
    // GPU pools: every instance's kernels at once, after all of them have stepped
    const renderer = this.#opts.renderer!;
    const now = this.time.value;
    for (const set of this.#gpuSets) {
      set.dispatch(renderer, view, !!frustum, now, !!this.#lights);
      set.updateMeshes(null);
    }
    for (const h of active) {
      const sim = h.sim!;
      if (sim.state === "stopped" && sim.particleCount === 0) continue;
      if (h._culled) {
        culled++;
        continue;
      }
      const gpu = this.#gpuOf.get(sim);
      // local-space pools follow the effect
      gpu?.local?.updateMeshes(sim.matrix);
      if (frustum) {
        const inBox = () => frustum.intersectsBox(box.set(box.min.set(bb[0], bb[1], bb[2]), box.max.set(bb[3], bb[4], bb[5])));
        let vis = sim.worldBounds(bb) && inBox();
        // GPU lanes: boxes from bounds read back a few frames ago, widened for the delay (unmeasured = visible).
        // Hidden lanes take effect next frame (begin()), as does pauseOffscreen.
        if (!vis && gpu) for (const g of gpu.lanes) if (!g.cullBox(bb, now, sim.transform.position) || inBox()) vis = true;
        h._visible = vis;
        if (!vis) {
          culled++;
          continue;
        }
      } else h._visible = true;
      if (gpu) for (const g of gpu.lanes) drawn += g.emitter.particleCount;
      const perEmitter = this.#effects.get(h.effectId)!.emitterBatches;
      for (const e of sim.emitters) {
        const list = perEmitter[e.template.index];
        if (list.length === 0) continue;
        drawn += e.buf.count; // once per emitter, however many renderers draw it (GPU emitters are counted below)
        const m = e.template.space === "local" ? sim.matrix : null;
        for (let k = 0; k < list.length; k++) list[k].batch.pack(e, m, list[k].member);
      }
    }
    for (const reg of this.#effects.values()) for (const b of reg.batches) b.end(view);
    for (const g of this.#groups.values()) {
      const gpu = g.gpu;
      if (gpu?.active) {
        // GPU members: the group sorts and draws on the GPU; the CPU batch only collects CPU members' particles
        g.batch.end(null);
        g.batch.mesh.visible = false;
        gpu.dispatch(renderer, view, { data: g.batch.packed, count: g.batch.instances }, g.material);
      } else {
        g.batch.end(view);
        g.batch.mesh.visible = true;
        if (gpu) gpu.mesh.visible = false;
      }
    }

    // per-particle lights: candidates from every instance in range (frustum-culled ones too: their light can
    // reach what is on screen), the most important ones lit
    const lights = this.#lights;
    if (lights) {
      lights.begin(view);
      for (const h of active) {
        if (h._culled) continue;
        const sim = h.sim!;
        const perEmitter = this.#effects.get(h.effectId)!.lights;
        for (const em of sim.emitters) {
          const srcs = perEmitter[em.template.index];
          if (!srcs?.length) continue;
          const g = em.gpu as GpuEmitter | null;
          for (let k = 0; k < srcs.length; k++) {
            if (g) this.#offerGpuLights(lights, srcs[k], g, k, now);
            else this.#offerCpuLights(lights, srcs[k], em, sim.matrix, sim.transform.scale);
          }
        }
      }
      lights.end();
    }

    // budget, feedforward: particle counts lag spawn decisions by a lifetime, so
    // reacting to the live count oscillates. Instead predict the steady population
    // (Little's law, demand × lifetime per emitter) and pick the scale that fits it.
    const budget = this.#budget;
    if (budget) {
      let target = scalableLoad > 0 ? Math.max(0, budget - fixedLoad) / scalableLoad : 1;
      // prediction error correction: if the live count is well over, lean in proportionally
      if (simulated > budget * 1.25) target *= (budget * 1.25) / simulated;
      target = Math.max(0.01, Math.min(1, target));
      this.#budgetScale += (target - this.#budgetScale) * Math.min(1, dt * 3);
    }

    this.#frameStats.particles = simulated;
    this.#frameStats.drawn = drawn;
    this.#frameStats.culled = culled;
    this.#frameStats.rejected = this.#rejected;
    this.#rejected = 0;
  }

  get stats(): ParticleWorldStats {
    let drawCalls = 0;
    for (const reg of this.#effects.values()) for (const b of reg.batches) if (b.instances > 0) drawCalls++;
    for (const g of this.#groups.values()) if (g.gpu?.active ? g.gpu.mesh.visible : g.batch.instances > 0) drawCalls++;
    for (const set of this.#gpuSets) drawCalls += set.drawCalls;
    const f = this.#frameStats;
    return {
      effects: this.#effects.size,
      instances: this.#active.length,
      particles: f.particles,
      drawnParticles: f.drawn,
      drawCalls,
      culledInstances: f.culled,
      budgetScale: this.#budgetScale,
      rejectedSpawns: f.rejected,
      lights: this.#lights?.active ?? 0,
    };
  }

  readonly #groups = new Map<string, SortGroup>();

  #warn(...args: unknown[]): void {
    if (!this.#opts.silent) console.warn(...args);
  }

  /**
   * @internal Every CPU batch in a deterministic order (effects in registration
   * order, then sort groups). WorkerParticleWorld relies on the main-thread and
   * worker worlds producing identical lists from identical registrations.
   */
  _batchList(): InstanceBatch[] {
    const out: InstanceBatch[] = [];
    for (const reg of this.#effects.values()) out.push(...reg.batches);
    for (const g of this.#groups.values()) out.push(g.batch);
    return out;
  }

  #group(name: string): SortGroup {
    let g = this.#groups.get(name);
    if (!g) {
      g = new SortGroup(name, { time: this.time, loadTexture: this.#loadTexture, hook: this.#opts.materialHook });
      this.#groups.set(name, g);
      this.object.add(g.batch.mesh);
    }
    return g;
  }

  /** Sort groups and how many renderers each holds (diagnostics). */
  get sortGroups(): { name: string; members: number }[] {
    return [...this.#groups.values()].map((g) => ({ name: g.name, members: g.memberCount }));
  }

  #disposeRegistered(reg: Registered): void {
    for (const b of reg.batches) b.dispose();
    for (const m of reg.materials) m.dispose();
    for (const t of reg.luts) t.dispose();
    for (const sim of reg.pool) this.#disposeGpu(sim);
    reg.pool.length = 0;
    if (reg.gpuPools) {
      this.#removeGpuSet(reg.gpuPools);
      reg.gpuPools = null;
    }
  }

  // ---- GPU emitters ------------------------------------------------------------

  readonly #gpuOf = new WeakMap<EffectSim, GpuAttachment>();
  /** Every pool set to dispatch: effects' shared sets and per-instance ones. */
  readonly #gpuSets = new Set<GpuPoolSet>();
  #gpuWarned = new Set<string>();

  /** Whether emitter `e` can run on the GPU; warns once with the reasons when it can't. */
  #gpuReady(e: EmitterTemplate, doc: EffectDoc): boolean {
    const r = this.#opts.renderer as (THREE.WebGPURenderer & { backend?: { isWebGPUBackend?: boolean } }) | undefined;
    const reasons = gpuSupport(e, doc);
    if (!r) reasons.unshift("no renderer was passed to ParticleWorld (options.renderer)");
    else if (!r.backend?.isWebGPUBackend) reasons.unshift("the renderer is not using WebGPU");
    if (reasons.length === 0) return true;
    const key = `${doc.id}/${e.id}`;
    if (!this.#gpuWarned.has(key)) {
      this.#gpuWarned.add(key);
      this.#warn(`elate-particles: "${doc.name}" / ${e.doc.name} runs on the CPU instead of the GPU: ${reasons.join("; ")}`);
    }
    return false;
  }

  /**
   * Which emitters run on the GPU: those asking for it that can, minus any
   * whose sub-emitter partner (source or target) stays on the CPU, since
   * events don't cross between the two.
   */
  #gpuPlacement(emitters: EmitterTemplate[], doc: EffectDoc): boolean[] {
    const on = emitters.map((e) => e.doc.sim === "gpu" && this.#gpuReady(e, doc));
    for (let changed = true; changed; ) {
      changed = false;
      for (const e of emitters) {
        if (!on[e.index]) continue;
        const off = gpuPartners(e, emitters).find((j) => !on[j]);
        if (off === undefined) continue;
        on[e.index] = false;
        changed = true;
        this.#warn(`elate-particles: "${doc.name}" / ${e.doc.name} runs on the CPU instead of the GPU: its sub-emitter partner ${emitters[off].doc.name} runs on the CPU (set sim: "gpu" on both)`);
      }
    }
    return on;
  }

  /** Sorts GPU emitters into the shared (batched) set or per-instance sets, by sub-emitter group. */
  #splitGpu(reg: Registered, onGpu: boolean[]): void {
    const emitters = reg.template.emitters;
    const seen = new Set<number>();
    for (const e of emitters) {
      if (!onGpu[e.index] || seen.has(e.index)) continue;
      // the sub-emitter group: events address the same lane in every pool of a set
      const group: number[] = [];
      const stack = [e.index];
      while (stack.length) {
        const i = stack.pop()!;
        if (seen.has(i)) continue;
        seen.add(i);
        group.push(i);
        stack.push(...gpuPartners(emitters[i], emitters).filter((j) => onGpu[j]));
      }
      const local = group.some((i) => emitters[i].space === "local");
      (local ? reg.gpuLocal : reg.gpuShared).push(...group.sort((a, b) => a - b));
    }
    reg.gpuShared.sort((a, b) => a - b);
    reg.gpuLocal.sort((a, b) => a - b);
  }

  #attachGpu(reg: Registered, sim: EffectSim): void {
    if (this.#gpuOf.has(sim) || (!reg.gpuShared.length && !reg.gpuLocal.length)) return;
    const emitters = reg.template.emitters;
    const at: GpuAttachment = { lanes: [], shared: null, sharedLanes: [], local: null };
    if (reg.gpuShared.length) {
      if (!reg.gpuPools) {
        // sized for maxInstances when the effect declares it (growing rebuilds the kernels)
        const lanes = Math.max(1, reg.template.doc.scalability?.maxInstances ?? GPU_INITIAL_LANES);
        reg.gpuPools = new GpuPoolSet(emitters, reg.gpuShared, reg.gpuDraws, this.object, lanes, true);
        this.#addGpuSet(reg.gpuPools);
      }
      const lanes = reg.gpuPools.acquire(sim);
      if (lanes) {
        at.shared = reg.gpuPools;
        at.sharedLanes = lanes;
        at.lanes.push(...lanes);
      } else this.#warn(`elate-particles: "${reg.template.doc.name}" has more GPU instances than its pools can hold; extra instances simulate nothing on the GPU`);
    }
    if (reg.gpuLocal.length) {
      // local-space groups: a single-lane set per instance, its meshes placed at the instance
      at.local = new GpuPoolSet(emitters, reg.gpuLocal, reg.gpuDraws, this.object, 1, false);
      at.lanes.push(...at.local.acquire(sim)!);
      this.#addGpuSet(at.local);
    }
    this.#gpuOf.set(sim, at);
  }

  #lightPick = new Int32Array(0);
  #lightSeed = new Float32Array(0);

  /** A CPU emitter's lights: per seed bucket, the particle with the highest seed (stable while it lives). */
  #offerCpuLights(out: ParticleLights, src: LightSource, em: EmitterSim, matrix: ArrayLike<number>, scale: number): void {
    const ratio = Math.min(1, src.r.ratio);
    const max = Math.floor(src.r.maxLights);
    const b = em.buf;
    if (!(ratio > 0) || !(max > 0) || b.count === 0) return;
    if (this.#lightPick.length < max) {
      this.#lightPick = new Int32Array(max);
      this.#lightSeed = new Float32Array(max);
    }
    const pick = this.#lightPick, best = this.#lightSeed;
    pick.fill(-1, 0, max);
    const seed = b.seed;
    for (let i = 0; i < b.count; i++) {
      const sd = seed[i];
      if (sd >= ratio) continue;
      const k = lightBucket(sd, ratio, max);
      if (pick[k] < 0 || sd > best[k]) {
        pick[k] = i;
        best[k] = sd;
      }
    }
    const local = em.template.space === "local";
    const m = matrix;
    for (let k = 0; k < max; k++) {
      const i = pick[k];
      if (i < 0) continue;
      let x = b.px[i], y = b.py[i], z = b.pz[i];
      let size = b.size[i];
      if (local) {
        const lx = x, ly = y, lz = z;
        x = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
        y = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
        z = m[2] * lx + m[6] * ly + m[10] * lz + m[14];
        size *= scale;
      }
      offerParticleLight(out, src, x, y, z, b.r[i], b.g[i], b.b[i], b.a[i], size, b.age[i] / b.life[i]);
    }
  }

  /** A GPU emitter's lights: its lane's latest gather, moved along each light's velocity for the reading's age. */
  #offerGpuLights(out: ParticleLights, src: LightSource, g: GpuEmitter, idx: number, now: number): void {
    const reading = g.lightReading(idx);
    if (!reading) return;
    const lag = Math.max(0, now - reading.t);
    const f = reading.ll.records;
    for (let k = 0; k < reading.ll.count; k++) {
      const o = k * LIGHT_RECORD;
      offerParticleLight(out, src, f[o] + f[o + 4] * lag, f[o + 1] + f[o + 5] * lag, f[o + 2] + f[o + 6] * lag, f[o + 8], f[o + 9], f[o + 10], f[o + 11], f[o + 3], f[o + 7]);
    }
  }

  /** Registers a pool set for dispatch, and its sort-group members with their groups' GPU halves. */
  #addGpuSet(set: GpuPoolSet): void {
    this.#gpuSets.add(set);
    for (const pool of set.pools)
      for (const m of pool.groupMembers) {
        const g = this.#group(m.name);
        g.gpu ??= new GpuSortGroup(m.name, this.object);
        g.gpu.addSource(pool, m.member);
      }
  }

  #removeGpuSet(set: GpuPoolSet): void {
    this.#gpuSets.delete(set);
    for (const g of this.#groups.values()) for (const pool of set.pools) g.gpu?.removePool(pool);
    set.dispose();
  }

  #teleportGpu(sim: EffectSim): void {
    for (const g of this.#gpuOf.get(sim)?.lanes ?? []) g.teleport(sim);
  }

  #disposeGpu(sim: EffectSim): void {
    const at = this.#gpuOf.get(sim);
    if (!at) return;
    at.shared?.release(at.sharedLanes);
    if (at.local) {
      this.#removeGpuSet(at.local);
      for (const g of at.lanes) if (g.emitter.gpu === g) g.emitter.gpu = null;
    }
    this.#gpuOf.delete(sim);
  }

  dispose(): void {
    for (const h of [...this.#active]) h.release();
    for (const reg of this.#effects.values()) this.#disposeRegistered(reg);
    this.#effects.clear();
    for (const g of this.#groups.values()) g.dispose();
    this.#groups.clear();
    this.#lights?.dispose();
    for (const t of this.#textures.values()) t.dispose();
    this.#textures.clear();
    this.object.removeFromParent();
  }
}
