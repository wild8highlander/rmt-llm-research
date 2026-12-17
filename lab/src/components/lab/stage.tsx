import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Environment, Lightformer, OrbitControls } from "@react-three/drei";
import {
  Bloom,
  BrightnessContrast,
  ChromaticAberration,
  EffectComposer,
  HueSaturation,
  Noise,
  SMAA,
  ToneMapping,
  Vignette,
} from "@react-three/postprocessing";
import { BlendFunction, ToneMappingMode } from "postprocessing";
import * as THREE from "three";
import {
  bbpLambda,
  dysonInit,
  dysonStep,
  hatanoNelson,
  mpBounds,
  mpDensity,
  mulberry32,
} from "@/lib/rmt/engine";
import { palette } from "@/lib/rmt/palette";
import { useLab } from "@/components/lab/store";

function Invalidate() {
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => {
    invalidate();
  });
  return null;
}

function Shell({ q, sigma2 }: { q: number; sigma2: number }) {
  const geom = useMemo(() => {
    const [lo, hi] = mpBounds(q, sigma2);
    const rings = 56;
    const segs = 72;
    const positions: number[] = [];
    const indices: number[] = [];
    let peak = 1e-6;
    const rhos: number[] = [];
    for (let i = 0; i <= rings; i++) {
      const lam = lo + ((hi - lo) * i) / rings;
      const rho = mpDensity(lam, q, sigma2);
      rhos.push(rho);
      if (rho > peak) peak = rho;
    }
    for (let i = 0; i <= rings; i++) {
      const y = (i / rings - 0.5) * 3.4;
      const r = 0.22 + (rhos[i] / peak) * 1.2;
      for (let j = 0; j <= segs; j++) {
        const a = (j / segs) * Math.PI * 2;
        positions.push(Math.cos(a) * r, y, Math.sin(a) * r);
      }
    }
    const row = segs + 1;
    for (let i = 0; i < rings; i++) {
      for (let j = 0; j < segs; j++) {
        const a = i * row + j;
        indices.push(a, a + 1, a + row, a + 1, a + row + 1, a + row);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    g.setIndex(indices);
    g.computeVertexNormals();
    return g;
  }, [q, sigma2]);

  return (
    <mesh geometry={geom}>
      <meshStandardMaterial
        color={palette.cyan}
        transparent
        opacity={0.22}
        roughness={0.2}
        metalness={0.05}
        side={THREE.DoubleSide}
        depthWrite={false}
      />
    </mesh>
  );
}

function yOf(lam: number, lo: number, hi: number): number {
  const span = Math.max(hi - lo, 1e-6);
  if (lam <= hi * 1.02) return ((lam - lo) / span - 0.5) * 3.4;
  return 1.72 + Math.asinh((lam - hi) / span) * 0.62;
}

function Beads({ evals, lo, hi }: { evals: number[]; lo: number; hi: number }) {
  const ref = useRef<THREE.InstancedMesh>(null);
  useLayoutEffect(() => {
    const mesh = ref.current;
    if (!mesh) return;
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    evals.forEach((lam, i) => {
      const outlier = lam > hi * 1.04;
      const ang = i * 2.399963229728653;
      const radius = outlier ? 1.35 : 0.45 + (Math.min(lam, hi) / Math.max(hi, 1e-6)) * 0.55;
      dummy.position.set(Math.cos(ang) * radius, yOf(lam, lo, hi), Math.sin(ang) * radius);
      const s = outlier ? 0.15 : 0.055;
      dummy.scale.setScalar(s);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      mesh.setColorAt(i, color.set(outlier ? palette.amber : palette.cyan));
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [evals, lo, hi]);

  if (evals.length === 0) return null;
  return (
    <instancedMesh key={evals.length} ref={ref} args={[undefined, undefined, evals.length]}>
      <sphereGeometry args={[1, 16, 12]} />
      <meshStandardMaterial
        roughness={0.32}
        metalness={0.18}
        emissive={palette.cyan}
        emissiveIntensity={0.22}
      />
    </instancedMesh>
  );
}

function SpectrumScene() {
  const measure = useLab((s) => s.measure);
  if (!measure) return null;
  return (
    <>
      <Shell q={measure.q} sigma2={measure.sigma2} />
      <Beads evals={measure.evals} lo={measure.lambdaMinus} hi={measure.lambdaPlus} />
    </>
  );
}

function BbpScene() {
  const sigma2 = useLab((s) => s.sigma2);
  const q = useLab((s) => s.q);
  const phi = useLab((s) => s.phi);
  const geom = useMemo(() => {
    const nq = 36;
    const np = 36;
    const positions = new Float32Array((nq + 1) * (np + 1) * 3);
    const colors = new Float32Array((nq + 1) * (np + 1) * 3);
    const cyan = new THREE.Color(palette.cyan);
    const amber = new THREE.Color(palette.amber);
    const mix = new THREE.Color();
    let ptr = 0;
    for (let iy = 0; iy <= np; iy++) {
      const p = (3.2 * iy) / np;
      for (let ix = 0; ix <= nq; ix++) {
        const qq = 0.08 + (0.88 * ix) / nq;
        const gap = bbpLambda(p, qq, sigma2) - mpBounds(qq, sigma2)[1];
        positions[ptr] = (qq - 0.52) * 7.2;
        positions[ptr + 1] = Math.asinh(gap / sigma2) * 0.95;
        positions[ptr + 2] = (p - 1.5) * 1.45;
        mix.copy(cyan).lerp(amber, gap > 0 ? Math.min(1, gap / (sigma2 * 1.4)) : 0);
        colors[ptr] = mix.r;
        colors[ptr + 1] = mix.g;
        colors[ptr + 2] = mix.b;
        ptr += 3;
      }
    }
    const index: number[] = [];
    const row = nq + 1;
    for (let iy = 0; iy < np; iy++) {
      for (let ix = 0; ix < nq; ix++) {
        const a = iy * row + ix;
        index.push(a, a + 1, a + row, a + 1, a + row + 1, a + row);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    g.setIndex(index);
    g.computeVertexNormals();
    return g;
  }, [sigma2]);

  const marker = useMemo(() => {
    const qq = Math.min(0.96, Math.max(0.08, q));
    const p = Math.min(3.2, Math.max(0, phi));
    const gap = bbpLambda(p, qq, sigma2) - mpBounds(qq, sigma2)[1];
    return new THREE.Vector3((qq - 0.52) * 7.2, Math.asinh(gap / sigma2) * 0.95 + 0.12, (p - 1.5) * 1.45);
  }, [q, phi, sigma2]);

  return (
    <>
      <mesh geometry={geom}>
        <meshStandardMaterial vertexColors roughness={0.55} metalness={0.04} side={THREE.DoubleSide} />
      </mesh>
      <mesh position={marker}>
        <sphereGeometry args={[0.16, 20, 16]} />
        <meshStandardMaterial
          color={palette.violet}
          emissive={palette.violet}
          emissiveIntensity={1.6}
          toneMapped={false}
        />
      </mesh>
    </>
  );
}

/**
 * Free convolution — the density of MP ⊞ free-Poisson, drawn as a glowing
 * ribbon with the plain Marchenko-Pastur law underneath for comparison.
 */
function FreeScene() {
  const curve = useLab((s) => s.freeCurve);

  /**
   * The frame of the ribbon is derived from the data itself: the support is
   * centred on the origin and both axes are scaled to fit the viewport, so
   * the picture stays readable whatever q and lambda are.
   */
  const frame = useMemo(() => {
    if (!curve) return null;
    const live = curve.points.filter((p) => p.density > 1e-4);
    if (live.length < 4) return null;
    let x0 = live[0].x;
    let x1 = live[0].x;
    let yMax = 1e-6;
    for (const p of live) {
      if (p.x < x0) x0 = p.x;
      if (p.x > x1) x1 = p.x;
      if (p.density > yMax) yMax = p.density;
    }
    // The reference Marchenko-Pastur curve has its own, higher peak.
    for (const p of curve.points) {
      if (p.mpDensity > yMax) yMax = p.mpDensity;
    }
    const centre = (x0 + x1) / 2;
    const width = Math.max(x1 - x0, 1e-6);
    const scale = 5.4 / Math.max(width, yMax * 1.6);
    const place = (x: number, density: number, z: number) =>
      new THREE.Vector3((x - centre) * scale, (density / yMax) * 2.5 - 1.15, z);
    return { place, yMax };
  }, [curve]);

  const ribbon = useMemo(() => {
    if (!curve || !frame) return null;
    const pts = curve.points
      .filter((p) => p.density > 1e-4)
      .map((p) => frame.place(p.x, p.density, 0));
    if (pts.length < 4) return null;
    const curve3 = new THREE.CatmullRomCurve3(pts, false, "catmullrom", 0.2);
    return new THREE.TubeGeometry(curve3, Math.min(220, pts.length * 3), 0.045, 12, false);
  }, [curve, frame]);

  const reference = useMemo(() => {
    if (!curve || !frame) return null;
    const pts = curve.points
      .filter((p) => p.mpDensity > 1e-4)
      .map((p) => frame.place(p.x, p.mpDensity, -1.05));
    if (pts.length < 4) return null;
    const curve3 = new THREE.CatmullRomCurve3(pts, false, "catmullrom", 0.2);
    return new THREE.TubeGeometry(curve3, Math.min(220, pts.length * 3), 0.028, 10, false);
  }, [curve, frame]);

  if (!curve || !ribbon || !frame) return null;

  const peak = frame.place(curve.peakX, curve.peak, 0);

  return (
    <>
      <mesh geometry={ribbon}>
        <meshStandardMaterial
          color={palette.violet}
          emissive={palette.violet}
          emissiveIntensity={0.9}
          roughness={0.25}
          metalness={0.1}
          toneMapped={false}
        />
      </mesh>
      {reference ? (
        <mesh geometry={reference}>
          <meshStandardMaterial
            color={palette.cyan}
            emissive={palette.cyan}
            emissiveIntensity={0.35}
            roughness={0.3}
            transparent
            opacity={0.85}
          />
        </mesh>
      ) : null}
      <mesh position={peak}>
        <sphereGeometry args={[0.11, 20, 16]} />
        <meshStandardMaterial
          color={palette.amber}
          emissive={palette.amber}
          emissiveIntensity={1.8}
          toneMapped={false}
        />
      </mesh>
    </>
  );
}

/**
 * The circular ensemble — the eigenvalue ring of a Haar-random unitary and
 * the spectral form factor it produces.
 */
function CircularScene() {
  const form = useLab((s) => s.circForm);
  const n = useLab((s) => s.circN);
  const seed = useLab((s) => s.circSeed);

  const phases = useMemo(() => {
    const rng = mulberry32((seed + 31) >>> 0);
    const out: number[] = [];
    for (let i = 0; i < Math.max(12, n); i++) out.push(rng() * Math.PI * 2);
    return out.sort((a, b) => a - b);
  }, [n, seed]);

  /**
   * The form factor of a single unitary is noisy by nature - the ramp only
   * emerges after averaging over the samples. The drawn ribbon is therefore
   * smoothed, and the universal ramp is drawn next to it as the reference.
   */
  const ribbons = useMemo(() => {
    if (!form) return null;
    const tau: number[] = [];
    const measured: number[] = [];
    const ramp: number[] = [];
    for (let i = 0; i < form.tau.length && form.tau[i] <= 2; i++) {
      tau.push(form.tau[i]);
      measured.push(form.measured[i]);
      ramp.push(form.ramp[i]);
    }
    if (tau.length < 4) return null;
    const smooth = measured.map((_, i) => {
      let sum = 0;
      let count = 0;
      for (let k = Math.max(0, i - 2); k <= Math.min(measured.length - 1, i + 2); k++) {
        sum += measured[k];
        count++;
      }
      return sum / count;
    });
    const place = (t: number, k: number, z: number) =>
      new THREE.Vector3((t - 1) * 1.75, Math.min(k, 1.25) * 1.75 - 1.05, z);
    const tube = (points: THREE.Vector3[], radius: number) => {
      const curve3 = new THREE.CatmullRomCurve3(points, false, "catmullrom", 0.15);
      return new THREE.TubeGeometry(curve3, Math.min(200, points.length * 3), radius, 10, false);
    };
    return {
      measured: tube(smooth.map((k, i) => place(tau[i], k, -1.6)), 0.03),
      ramp: tube(ramp.map((k, i) => place(tau[i], k, -1.6)), 0.018),
    };
  }, [form]);

  const beads = useRef<THREE.InstancedMesh>(null);
  useLayoutEffect(() => {
    const mesh = beads.current;
    if (!mesh) return;
    const dummy = new THREE.Object3D();
    phases.forEach((theta, i) => {
      dummy.position.set(Math.cos(theta) * 1.12, Math.sin(theta) * 1.12, 0);
      dummy.scale.setScalar(0.05);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    });
    mesh.instanceMatrix.needsUpdate = true;
  }, [phases]);

  return (
    <>
      {/* The eigenvalue circle and its beads share one tilted frame. */}
      <group rotation={[0.44, 0.18, 0]}>
        <mesh>
          <torusGeometry args={[1.12, 0.008, 8, 160]} />
          <meshStandardMaterial color={palette.line} emissive={palette.cyan} emissiveIntensity={0.25} />
        </mesh>
        <instancedMesh ref={beads} args={[undefined, undefined, phases.length]}>
          <sphereGeometry args={[1, 12, 10]} />
          <meshStandardMaterial
            color={palette.cyan}
            emissive={palette.cyan}
            emissiveIntensity={0.85}
            roughness={0.25}
            toneMapped={false}
          />
        </instancedMesh>
      </group>
      {ribbons ? (
        <mesh geometry={ribbons.measured}>
          <meshStandardMaterial
            color={palette.amber}
            emissive={palette.amber}
            emissiveIntensity={0.8}
            roughness={0.25}
            toneMapped={false}
          />
        </mesh>
      ) : null}
      {ribbons ? (
        <mesh geometry={ribbons.ramp}>
          <meshStandardMaterial
            color={palette.violet}
            emissive={palette.violet}
            emissiveIntensity={1.1}
            roughness={0.25}
            toneMapped={false}
          />
        </mesh>
      ) : null}
      <mesh position={[0, 0.7, -1.6]}>
        <sphereGeometry args={[0.09, 18, 14]} />
        <meshStandardMaterial
          color={palette.violet}
          emissive={palette.violet}
          emissiveIntensity={1.6}
          toneMapped={false}
        />
      </mesh>
    </>
  );
}

function DysonScene() {
  const n = useLab((s) => s.dysonN);
  const beta = useLab((s) => s.beta);
  const running = useLab((s) => s.dysonRun);
  const ref = useRef<THREE.InstancedMesh>(null);
  const x = useRef<Float64Array>(dysonInit(n, 3));
  const rng = useRef(mulberry32(19));
  const reduce = useRef(false);

  useEffect(() => {
    x.current = dysonInit(n, 3 + n);
    rng.current = mulberry32(19 + n * 13 + beta);
    reduce.current = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }, [n, beta]);

  useFrame((_, delta) => {
    const mesh = ref.current;
    if (!mesh) return;
    const dt = Math.min(delta, 0.05);
    if (running && !reduce.current) {
      const sub = 4;
      for (let s = 0; s < sub; s++) dysonStep(x.current, beta, dt / sub, rng.current);
    }
    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    const arr = x.current;
    let i = 0;
    for (let k = 0; k < arr.length; k++) {
      const lam = arr[k];
      const outlier = Math.abs(lam) > 1.45;
      const ang = k * 2.399963229728653;
      const radius = outlier ? 1.5 : 0.7;
      dummy.position.set(Math.cos(ang) * radius, lam * 1.05, Math.sin(ang) * radius);
      dummy.scale.setScalar(outlier ? 0.16 : 0.06);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      mesh.setColorAt(i, color.set(outlier ? palette.amber : palette.cyan));
      i++;
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  });

  return (
    <instancedMesh key={n} ref={ref} args={[undefined, undefined, n]}>
      <sphereGeometry args={[1, 16, 12]} />
      <meshStandardMaterial roughness={0.32} metalness={0.18} emissive={palette.cyan} emissiveIntensity={0.2} />
    </instancedMesh>
  );
}

function NhseScene() {
  const n = useLab((s) => s.hnN);
  const gamma = useLab((s) => s.gamma);
  const delta = useLab((s) => s.delta);
  const geom = useMemo(() => {
    const periodic = hatanoNelson(n, gamma, "periodic");
    const open = hatanoNelson(n, gamma, "open");
    const positions: number[] = [];
    const colors: number[] = [];
    const cyan = new THREE.Color(palette.cyan);
    const amber = new THREE.Color(palette.amber);
    for (const p of periodic) {
      positions.push(p.re + delta, p.im, 0);
      colors.push(cyan.r, cyan.g, cyan.b);
    }
    for (const p of open) {
      positions.push(p.re + delta, p.im, 0.15);
      colors.push(amber.r, amber.g, amber.b);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    return g;
  }, [n, gamma, delta]);

  return (
    <points geometry={geom}>
      <pointsMaterial size={0.09} vertexColors />
    </points>
  );
}

function ThermoScene() {
  const mu = useLab((s) => s.mu);
  const beta = useLab((s) => s.caputoBeta);
  const geom = useMemo(() => {
    const nu = 32;
    const nb = 28;
    const positions = new Float32Array((nu + 1) * (nb + 1) * 3);
    const colors = new Float32Array((nu + 1) * (nb + 1) * 3);
    const violet = new THREE.Color(palette.violet);
    const amber = new THREE.Color(palette.amber);
    const mix = new THREE.Color();
    let ptr = 0;
    for (let ib = 0; ib <= nb; ib++) {
      const b = 0.22 + (0.7 * ib) / nb;
      for (let iu = 0; iu <= nu; iu++) {
        const m = 0.35 + (2.8 * iu) / nu;
        const t = Math.pow(m, -1 / b);
        const y = Math.min(3.2, Math.log10(t));
        positions[ptr] = (m - 1.7) * 2.3;
        positions[ptr + 1] = y - 0.6;
        positions[ptr + 2] = (b - 0.55) * 8;
        mix.copy(violet).lerp(amber, Math.min(1, y / 2.4));
        colors[ptr] = mix.r;
        colors[ptr + 1] = mix.g;
        colors[ptr + 2] = mix.b;
        ptr += 3;
      }
    }
    const index: number[] = [];
    const row = nu + 1;
    for (let ib = 0; ib < nb; ib++) {
      for (let iu = 0; iu < nu; iu++) {
        const a = ib * row + iu;
        index.push(a, a + 1, a + row, a + 1, a + row + 1, a + row);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    g.setIndex(index);
    g.computeVertexNormals();
    return g;
  }, []);

  const marker = useMemo(() => {
    const m = Math.min(3.15, Math.max(0.35, mu));
    const b = Math.min(0.92, Math.max(0.22, beta));
    const y = Math.min(3.2, Math.log10(Math.pow(m, -1 / b)));
    return new THREE.Vector3((m - 1.7) * 2.3, y - 0.48, (b - 0.55) * 8);
  }, [mu, beta]);

  return (
    <>
      <mesh geometry={geom}>
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.62} metalness={0.02} />
      </mesh>
      <mesh position={marker}>
        <sphereGeometry args={[0.14, 18, 14]} />
        <meshStandardMaterial
          color={palette.cyan}
          emissive={palette.cyan}
          emissiveIntensity={1.4}
          toneMapped={false}
        />
      </mesh>
    </>
  );
}

function SceneBody({ bench }: { bench: string }) {
  if (bench === "bbp") return <BbpScene />;
  if (bench === "dyson") return <DysonScene />;
  if (bench === "nhse") return <NhseScene />;
  if (bench === "thermo") return <ThermoScene />;
  if (bench === "free") return <FreeScene />;
  if (bench === "circular") return <CircularScene />;
  return <SpectrumScene />;
}

const CAMERA: Record<string, [number, number, number]> = {
  spectrum: [2.6, 1.3, 4.9],
  probe: [2.6, 1.3, 4.9],
  bbp: [5.2, 3.1, 5.6],
  dyson: [0.2, 1.5, 5.8],
  nhse: [0, 0.4, 7.6],
  thermo: [4.2, 2.9, 5.6],
  free: [0.2, 1.5, 5.3],
  circular: [1.4, 2.2, 4.6],
};

const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

/**
 * Camera choreography — the view flies to the new bench instead of cutting.
 * The move is damped and arced so it reads like a camera, not a jump.
 */
function CinematicCamera({
  target,
  reduce,
  controls,
}: {
  target: [number, number, number];
  reduce: boolean;
  controls: React.RefObject<{ update: () => void } | null>;
}) {
  const { camera } = useThree();
  const state = useRef({
    from: new THREE.Vector3(...target),
    to: new THREE.Vector3(...target),
    t: 1,
    key: "",
  });

  useEffect(() => {
    const key = target.join(",");
    if (key === state.current.key) return;
    const first = state.current.key === "";
    state.current.key = key;
    state.current.from.copy(camera.position);
    state.current.to.set(...target);
    state.current.t = reduce ? 1 : 0;
    if (first && !reduce) {
      // Intro: start wide and drift in.
      state.current.from.set(target[0] * 2.6 + 1.4, target[1] * 2.4 + 1.2, target[2] * 2.3 + 2.2);
    }
  }, [target, reduce, camera]);

  useFrame((_, delta) => {
    const s = state.current;
    if (s.t >= 1) return;
    s.t = Math.min(1, s.t + delta / 1.35);
    const e = easeInOut(s.t);
    camera.position.lerpVectors(s.from, s.to, e);
    camera.position.y += Math.sin(e * Math.PI) * 0.32;
    camera.lookAt(0, 0, 0);
    if (controls.current) controls.current.update();
  });

  return null;
}

export function Stage() {
  const bench = useLab((s) => s.bench);
  const [reduce, setReduce] = useState(false);
  const controls = useRef<{ update: () => void } | null>(null);

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const apply = () => setReduce(media.matches);
    apply();
    media.addEventListener("change", apply);
    return () => media.removeEventListener("change", apply);
  }, []);

  const camera = CAMERA[bench] ?? CAMERA.spectrum;

  return (
    <Canvas
      camera={{ position: camera, fov: 42 }}
      dpr={[1, 1.6]}
      frameloop={!reduce ? "always" : "demand"}
      gl={{ antialias: false, alpha: false, powerPreference: "high-performance" }}
      onCreated={({ gl }) => {
        gl.toneMapping = THREE.ACESFilmicToneMapping;
        gl.setClearColor(palette.bg);
      }}
    >
      {/* Distance fog: the far edge of the scene dissolves into the void. */}
      <fogExp2 attach="fog" args={[palette.bg, 0.05]} />

      <hemisphereLight args={[palette.ink, palette.bg, 0.55]} />
      <directionalLight position={[4, 6, 3]} intensity={1.5} color="#eaf6ff" />
      <pointLight position={[-4, 1.5, -2]} intensity={9} color={palette.violet} distance={20} />
      <pointLight position={[3.5, -1.6, 2.4]} intensity={5} color={palette.cyan} distance={16} />

      {/* Studio reflections without downloading an HDRI. */}
      <Environment resolution={192} frames={1}>
        <Lightformer form="ring" intensity={2.2} color={palette.cyan} scale={9} position={[0, 5, -8]} />
        <Lightformer form="rect" intensity={1.4} color={palette.violet} scale={[10, 4, 1]} position={[-6, 1, 3]} rotation={[0, Math.PI / 2, 0]} />
        <Lightformer form="rect" intensity={0.9} color={palette.amber} scale={[6, 3, 1]} position={[6, -2, 2]} rotation={[0, -Math.PI / 2, 0]} />
      </Environment>

      <SceneBody bench={bench} />
      <CinematicCamera target={camera} reduce={reduce} controls={controls} />
      <OrbitControls
        ref={controls as never}
        enablePan={false}
        enableDamping
        dampingFactor={0.08}
        minDistance={2.4}
        maxDistance={14}
        autoRotate={!reduce && bench !== "dyson"}
        autoRotateSpeed={0.35}
      />
      <Invalidate />

      <EffectComposer multisampling={0} enableNormalPass={false}>
        <Bloom
          intensity={0.85}
          luminanceThreshold={0.22}
          luminanceSmoothing={0.32}
          mipmapBlur
          radius={0.72}
        />
        <ChromaticAberration
          offset={[0.00055, 0.00055]}
          radialModulation
          modulationOffset={0.42}
          blendFunction={BlendFunction.NORMAL}
        />
        {/* Colour grade: a touch of contrast, a little less saturation. */}
        <BrightnessContrast brightness={-0.012} contrast={0.07} />
        <HueSaturation saturation={-0.05} />
        <Noise premultiply blendFunction={BlendFunction.ADD} opacity={reduce ? 0.05 : 0.11} />
        <Vignette offset={0.26} darkness={0.72} eskil={false} />
        <ToneMapping mode={ToneMappingMode.ACES_FILMIC} />
        <SMAA />
      </EffectComposer>
    </Canvas>
  );
}
