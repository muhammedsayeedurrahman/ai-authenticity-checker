import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';

/**
 * Scroll-Driven 8-Assembly Exploded Optical Forensic Instrument (Three.js).
 *
 * Independently controllable precision mechanical & optical assemblies aligned
 * along one shared optical Z-axis:
 *   1. Front optical cover            (frontCover)
 *   2. Outer retaining ring           (retainingRing)
 *   3. Primary optical glass dome     (opticalGlass)
 *   4. Secondary optical lens doublet (secondaryGlass)
 *   5. Rose-copper internal element   (copperElement + internal illumination)
 *   6. Central sensor assembly        (sensorAssembly)
 *   7. Inner mechanical barrel        (innerBarrel)
 *   8. Outer graphite chassis         (outerChassis)
 *
 * Scroll progress p in [0, 1] maps deterministically (forward & reverse):
 *   0.00 - 0.12 : Stage 01 — Fully assembled instrument
 *   0.12 - 0.24 : Stage 02 — Front optical cover separates
 *   0.24 - 0.37 : Stage 03 — Outer retaining ring moves forward
 *   0.37 - 0.50 : Stage 04 — Transparent optical layers separate
 *   0.50 - 0.63 : Stage 05 — Copper optical element is revealed
 *   0.63 - 0.76 : Stage 06 — Internal mechanical assembly becomes visible
 *   0.76 - 0.88 : Stage 07 — Complete exploded view
 *   0.88 - 1.00 : Stage 08 — All components return to their assembled positions
 */

function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

function smoothstep(edge0, edge1, x) {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/**
 * Pure deterministic kinematics function of scroll progress p in [0, 1].
 * Guarantees exact forward & reverse scrubbing across all 8 stages with zero clipping.
 */
function evaluateInstrumentKinematics(p) {
  // Master reassembly envelope: 1.0 through Stage 07, smoothly returns to 0.0 during Stage 08 (0.87 -> 0.99)
  const reassemble = 1 - smoothstep(0.87, 0.99, p);

  // Sequential 8-stage mechanical curves (each multiplied by reassemble)
  const releaseFront = smoothstep(0.11, 0.24, p) * reassemble;
  const sepRing = smoothstep(0.24, 0.37, p) * reassemble;
  const sepGlass = smoothstep(0.37, 0.50, p) * reassemble;
  const revealCopper = smoothstep(0.50, 0.63, p) * reassemble;
  const revealMechanics = smoothstep(0.63, 0.76, p) * reassemble;
  const fullExplode = smoothstep(0.76, 0.86, p) * reassemble;

  // Independently computed Z offsets along optical axis (strictly ordered -> zero interpenetration)
  const frontCoverZ =
    0.70 + releaseFront * 0.68 + sepRing * 0.34 + sepGlass * 0.34 + revealCopper * 0.16 + revealMechanics * 0.12 + fullExplode * 0.16;
  const retainingRingZ =
    0.55 + sepRing * 0.54 + sepGlass * 0.32 + revealCopper * 0.14 + revealMechanics * 0.10 + fullExplode * 0.12;
  const opticalGlassZ =
    0.40 + sepGlass * 0.42 + revealCopper * 0.14 + revealMechanics * 0.08 + fullExplode * 0.10;
  const secondaryGlassZ =
    0.26 + sepGlass * 0.14 + revealCopper * 0.12 + revealMechanics * 0.06 + fullExplode * 0.06;
  const copperElementZ =
    0.10 + revealCopper * 0.14 + revealMechanics * 0.02 - fullExplode * 0.02;
  const sensorAssemblyZ =
    -0.08 - revealCopper * 0.08 - revealMechanics * 0.30 - fullExplode * 0.18;
  const innerBarrelZ =
    -0.30 - revealMechanics * 0.46 - fullExplode * 0.34;
  const outerChassisZ =
    -0.58 - revealMechanics * 0.56 - fullExplode * 0.54;

  // Controlled internal rose-copper illumination (peaks during Stage 05–07, dims on Stage 08 reassembly)
  const copperGlow = smoothstep(0.47, 0.62, p) * (1 - smoothstep(0.84, 0.97, p));

  // Subtle controlled 3/4 camera push during Copper Reveal & wider framing during Complete Exploded View
  const depthPush = smoothstep(0.48, 0.63, p) * (1 - smoothstep(0.66, 0.78, p));
  const wideInspect = (revealMechanics * 0.55 + fullExplode * 0.65);

  // Framing pulls the camera back so the separated stack never touches the viewport edge
  const FRAMING = 1.15 + smoothstep(0.4, 0.62, p) * (1 - smoothstep(0.8, 0.92, p)) * 0.16;
  const camX = (3.20 + wideInspect * 1.15 - depthPush * 0.15) * FRAMING;
  const camY = (1.45 + wideInspect * 0.38 - depthPush * 0.06) * FRAMING;
  const camZ = (4.75 + wideInspect * 1.15 - depthPush * 0.24) * FRAMING;

  // Subtle precision three-quarter framing shift (no uncontrolled spinning)
  const yaw = -0.46 + releaseFront * 0.06 + sepRing * 0.06 + sepGlass * 0.07 + revealMechanics * 0.08 + fullExplode * 0.08;
  const dialAngle = releaseFront * 0.6 + sepRing * 0.8 + sepGlass * 0.9 + revealCopper * 1.0 + revealMechanics * 0.8 + fullExplode * 0.6;

  return {
    frontCoverZ,
    retainingRingZ,
    opticalGlassZ,
    secondaryGlassZ,
    copperElementZ,
    sensorAssemblyZ,
    innerBarrelZ,
    outerChassisZ,
    copperGlow,
    camX,
    camY,
    camZ,
    yaw,
    dialAngle,
  };
}

/** Procedural industrial studio lightbox PMREM environment for physically plausible metal & glass reflections */
function createStudioEnvironment(renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x0b0a0a);

  const panels = [];
  const addPanel = (hex, intensity, pos, rot, scale) => {
    const geo = new THREE.PlaneGeometry(1, 1);
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(hex).multiplyScalar(intensity),
      side: THREE.DoubleSide,
    });
    const m = new THREE.Mesh(geo, mat);
    m.position.set(...pos);
    m.rotation.set(...rot);
    m.scale.set(...scale);
    envScene.add(m);
    panels.push({ geo, mat });
  };

  addPanel(0xf3ede6, 3.8, [0, 7.5, 2.0], [Math.PI / 2, 0, 0], [11, 6, 1]);
  addPanel(0xd4846a, 4.6, [7.4, 2.0, 2.5], [0, -Math.PI / 2, 0], [8, 5, 1]);
  addPanel(0xf3ede6, 2.8, [-6.5, 2.8, 4.8], [0, Math.PI / 3, 0], [3.5, 7, 1]);
  addPanel(0xb66c43, 3.2, [-3.0, 3.5, -7.2], [0, 0, 0], [9, 3.5, 1]);
  addPanel(0x281e19, 1.1, [0, -6.5, 0], [-Math.PI / 2, 0, 0], [14, 14, 1]);
  // Long strip lights give machined rings crisp elongated highlights
  addPanel(0xf3ede6, 5.2, [-7.6, 0.4, 0.6], [0, Math.PI / 2, 0], [0.7, 9, 1]);
  addPanel(0xf3ede6, 4.2, [3.2, 6.8, -5.4], [Math.PI / 2.6, 0, 0], [9, 0.8, 1]);
  addPanel(0x8fa3b8, 1.3, [0, 1.2, 8.0], [0, Math.PI, 0], [10, 4, 1]);

  const rt = pmrem.fromScene(envScene, 0.032);
  panels.forEach(({ geo, mat }) => {
    geo.dispose();
    mat.dispose();
  });
  pmrem.dispose();
  return rt;
}

/** Procedural engraved optical ring calibration scale texture */
function createRingScaleTexture() {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.clearRect(0, 0, 512, 512);
  ctx.translate(256, 256);

  for (let i = 0; i < 96; i += 1) {
    const a = (i / 96) * Math.PI * 2;
    const major = i % 8 === 0;
    const rOut = 240;
    const rIn = major ? 212 : 226;
    ctx.strokeStyle = major ? 'rgba(212, 132, 106, 0.9)' : 'rgba(243, 237, 230, 0.32)';
    ctx.lineWidth = major ? 2.4 : 1.1;
    ctx.beginPath();
    ctx.moveTo(Math.cos(a) * rIn, Math.sin(a) * rIn);
    ctx.lineTo(Math.cos(a) * rOut, Math.sin(a) * rOut);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.anisotropy = 4;
  return tex;
}

/** Procedural silicon optical sensor die & fine copper busbar trace texture */
function createSensorDieTexture() {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.fillStyle = '#151312';
  ctx.fillRect(0, 0, 512, 512);

  // Subtle concentric copper circuit traces around central sensor window
  ctx.strokeStyle = 'rgba(212, 132, 106, 0.45)';
  ctx.lineWidth = 2;
  for (let i = 0; i < 16; i += 1) {
    const a = (i / 16) * Math.PI * 2;
    ctx.beginPath();
    ctx.moveTo(256 + Math.cos(a) * 105, 256 + Math.sin(a) * 105);
    ctx.lineTo(256 + Math.cos(a) * 215, 256 + Math.sin(a) * 215);
    ctx.stroke();
  }

  // Central sensor silicon die grid
  const grd = ctx.createLinearGradient(156, 156, 356, 356);
  grd.addColorStop(0, '#1e242b');
  grd.addColorStop(0.5, '#2b2421');
  grd.addColorStop(1, '#14171d');
  ctx.fillStyle = grd;
  ctx.fillRect(164, 164, 184, 184);

  ctx.strokeStyle = 'rgba(212, 132, 106, 0.75)';
  ctx.lineWidth = 3;
  ctx.strokeRect(164, 164, 184, 184);

  // Micro pixel-array grid inside die
  ctx.strokeStyle = 'rgba(243, 237, 230, 0.14)';
  ctx.lineWidth = 1;
  for (let p = 180; p < 348; p += 16) {
    ctx.beginPath();
    ctx.moveTo(p, 164);
    ctx.lineTo(p, 348);
    ctx.moveTo(164, p);
    ctx.lineTo(348, p);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.anisotropy = 4;
  return tex;
}

/** Build a precision hollow machined ring via ExtrudeGeometry */
function createHollowRingGeo(outerR, innerR, depth, bevel = 0.025, detail = 1) {
  const shape = new THREE.Shape();
  shape.absarc(0, 0, outerR, 0, Math.PI * 2, false);
  const hole = new THREE.Path();
  hole.absarc(0, 0, innerR, 0, Math.PI * 2, true);
  shape.holes.push(hole);

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: bevel > 0,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: detail < 1 ? 3 : 5,
    curveSegments: Math.round(160 * detail),
  });
  geo.translate(0, 0, -depth / 2);
  return geo;
}

/** Build a knurled copper side dial */
function createSideDial(radius, thickness, copperMat, darkMat, track, detail = 1) {
  const g = new THREE.Group();
  const drum = new THREE.Mesh(track(new THREE.CylinderGeometry(radius, radius, thickness, Math.round(128 * detail))), copperMat);
  const hub = new THREE.Mesh(track(new THREE.CylinderGeometry(radius * 0.55, radius * 0.6, thickness + 0.03, 64)), darkMat);
  g.add(drum, hub);

  const toothGeo = track(new THREE.BoxGeometry(0.028, thickness * 0.85, 0.045));
  for (let i = 0; i < 20; i += 1) {
    const a = (i / 20) * Math.PI * 2;
    const t = new THREE.Mesh(toothGeo, copperMat);
    t.position.set(Math.cos(a) * (radius + 0.01), 0, Math.sin(a) * (radius + 0.01));
    t.rotation.y = -a;
    g.add(t);
  }
  return g;
}

export default function ExplodedOpticalCore3D({
  progressRef = null,
  fixedProgress = null,
  poster = '/media/proofyx/posters/exploded-supporting-225b6ba9.jpg',
  className = '',
  interactiveParallax = true,
  captureRef = null,
}) {
  const mountRef = useRef(null);
  const fixedProgressRef = useRef(fixedProgress);
  const [fallbackMode, setFallbackMode] = useState(false);

  useEffect(() => {
    fixedProgressRef.current = fixedProgress;
  }, [fixedProgress]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container || typeof window === 'undefined') return undefined;

    const prefersReduced =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) {
      setFallbackMode(true);
      return undefined;
    }

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
      });
    } catch {
      setFallbackMode(true);
      return undefined;
    }

    const isMobile = window.innerWidth < 768;
    // Phones render half the radial segments; silhouettes stay smooth at their pixel density
    const detail = isMobile ? 0.5 : 1;
    const seg = (n) => Math.round(n * detail);
    const width = container.clientWidth || 640;
    const height = container.clientHeight || 420;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isMobile ? 1.5 : 2));
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.18;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);
    // Offline capture mode (dev capture page only): opaque brand-black backdrop so frames encode cleanly.
    if (captureRef) {
      renderer.setClearColor(0x0b0a0a, 1);
      renderer.toneMappingExposure = 1.55;
    }

    const scene = new THREE.Scene();
    const envTarget = createStudioEnvironment(renderer);
    scene.environment = envTarget.texture;

    const camera = new THREE.PerspectiveCamera(32, width / height, 0.1, 60);

    // Restrained studio lighting
    const hemi = new THREE.HemisphereLight(0xf3ede6, 0x161312, 0.55);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff4e8, 2.3);
    keyLight.position.set(4.5, 6.0, 5.5);
    scene.add(keyLight);

    const copperRim = new THREE.PointLight(0xd4846a, 4.4, 15, 1.5);
    copperRim.position.set(-4.2, 2.4, 2.2);
    scene.add(copperRim);

    // Controlled internal illumination for Scene 04 (Rose-Copper Internal Reveal)
    const internalCopperLight = new THREE.PointLight(0xd4846a, 0.0, 5.5, 1.6);
    internalCopperLight.position.set(0, 0, 0.25);

    const disposables = [];
    const track = (item) => {
      if (item) disposables.push(item);
      return item;
    };

    // PBR Materials matching ProofyX (#0B0A0A, #161312, #201C19, #D4846A, #B66C43, #F3EDE6)
    const graphiteMat = track(
      new THREE.MeshPhysicalMaterial({
        clearcoat: 0.45,
        clearcoatRoughness: 0.28,
        color: 0x221f1d,
        metalness: 0.78,
        roughness: 0.34,
        envMapIntensity: 1.45,
      }),
    );

    const darkAnodizedMat = track(
      new THREE.MeshPhysicalMaterial({
        clearcoat: 0.3,
        clearcoatRoughness: 0.35,
        color: 0x151312,
        metalness: 0.72,
        roughness: 0.38,
        envMapIntensity: 1.2,
      }),
    );

    const titaniumMat = track(
      new THREE.MeshPhysicalMaterial({
        clearcoat: 0.25,
        clearcoatRoughness: 0.3,
        anisotropy: 0.55,
        color: 0x6c6660,
        metalness: 0.90,
        roughness: 0.25,
        envMapIntensity: 1.65,
      }),
    );

    const roseCopperMat = track(
      new THREE.MeshPhysicalMaterial({
        clearcoat: 0.6,
        clearcoatRoughness: 0.16,
        color: 0xd4846a,
        metalness: 0.92,
        roughness: 0.22,
        envMapIntensity: 1.75,
      }),
    );

    const deepCopperMat = track(
      new THREE.MeshPhysicalMaterial({
        clearcoat: 0.5,
        clearcoatRoughness: 0.2,
        color: 0xb66c43,
        metalness: 0.88,
        roughness: 0.26,
        envMapIntensity: 1.55,
      }),
    );

    const translucentCopperMat = track(
      new THREE.MeshPhysicalMaterial({
        color: 0xd4846a,
        emissive: new THREE.Color(0xb66c43),
        emissiveIntensity: 0.18,
        metalness: 0.16,
        roughness: 0.10,
        clearcoat: 1.0,
        clearcoatRoughness: 0.06,
        ior: 1.52,
        transparent: true,
        opacity: 0.74,
        envMapIntensity: 2.0,
      }),
    );

    const clearGlassMat = track(
      new THREE.MeshPhysicalMaterial({
        color: 0xe8e2db,
        metalness: 0.04,
        roughness: 0.04,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
        ior: 1.54,
        reflectivity: 1.0,
        transparent: true,
        opacity: 0.36,
        envMapIntensity: 2.6,
      }),
    );

    const root = new THREE.Group();
    scene.add(root);
    root.add(internalCopperLight);

    // ─── COMPONENT 1: Front Optical Cover ───
    const frontCover = new THREE.Group();
    const coverRing = new THREE.Mesh(
      track(createHollowRingGeo(1.18, 0.82, 0.10, 0.025, detail)),
      graphiteMat,
    );
    frontCover.add(coverRing);

    const coverInnerRim = new THREE.Mesh(
      track(new THREE.TorusGeometry(0.83, 0.02, 24, seg(192))),
      roseCopperMat,
    );
    coverInnerRim.position.z = 0.055;
    frontCover.add(coverInnerRim);

    const boltGeo = track(new THREE.CylinderGeometry(0.032, 0.032, 0.025, 10));
    for (let i = 0; i < 8; i += 1) {
      const a = (i / 8) * Math.PI * 2 + Math.PI / 8;
      const b = new THREE.Mesh(boltGeo, titaniumMat);
      b.rotation.x = Math.PI / 2;
      b.position.set(Math.cos(a) * 1.02, Math.sin(a) * 1.02, 0.065);
      frontCover.add(b);
    }
    root.add(frontCover);

    // ─── COMPONENT 2: Outer Retaining Ring ───
    const retainingRing = new THREE.Group();
    const retRingMesh = new THREE.Mesh(
      track(createHollowRingGeo(1.12, 0.86, 0.09, 0.018, detail)),
      titaniumMat,
    );
    retainingRing.add(retRingMesh);

    const scaleTex = track(createRingScaleTexture());
    const scaleDiskMat = track(
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        map: scaleTex,
        transparent: true,
        metalness: 0.5,
        roughness: 0.35,
      }),
    );
    const scaleDisk = new THREE.Mesh(
      track(new THREE.RingGeometry(0.87, 1.10, 64)),
      scaleDiskMat,
    );
    scaleDisk.position.z = 0.064;
    retainingRing.add(scaleDisk);
    root.add(retainingRing);

    // ─── COMPONENT 3: Transparent Optical Glass Element ───
    const opticalGlass = new THREE.Group();
    const glassCell = new THREE.Mesh(
      track(createHollowRingGeo(0.92, 0.82, 0.10, 0.012, detail)),
      darkAnodizedMat,
    );
    opticalGlass.add(glassCell);

    const convexGlassGeo = track(
      new THREE.SphereGeometry(1.12, 56, 28, 0, Math.PI * 2, 0, Math.PI * 0.26),
    );
    convexGlassGeo.rotateX(Math.PI / 2);
    const frontGlassDome = new THREE.Mesh(convexGlassGeo, clearGlassMat);
    frontGlassDome.position.z = -0.78;
    opticalGlass.add(frontGlassDome);

    const glassRimRing = new THREE.Mesh(
      track(new THREE.TorusGeometry(0.83, 0.012, 24, seg(192))),
      titaniumMat,
    );
    glassRimRing.position.z = 0.05;
    opticalGlass.add(glassRimRing);
    root.add(opticalGlass);

    // ─── COMPONENT 4: Secondary Transparent Optical Lens Doublet ───
    const secondaryGlass = new THREE.Group();
    const secondaryCell = new THREE.Mesh(
      track(createHollowRingGeo(0.86, 0.76, 0.075, 0.01, detail)),
      titaniumMat,
    );
    secondaryGlass.add(secondaryCell);

    const flatLensDisc = new THREE.Mesh(
      track(new THREE.CylinderGeometry(0.77, 0.77, 0.032, seg(128))),
      clearGlassMat,
    );
    flatLensDisc.rotation.x = Math.PI / 2;
    secondaryGlass.add(flatLensDisc);

    const secondaryRim = new THREE.Mesh(
      track(new THREE.TorusGeometry(0.77, 0.014, 24, seg(192))),
      roseCopperMat,
    );
    secondaryRim.position.z = 0.025;
    secondaryGlass.add(secondaryRim);
    root.add(secondaryGlass);

    // ─── COMPONENT 5: Rose-Copper Internal Optical Element ───
    const copperElement = new THREE.Group();
    const copperHousing = new THREE.Mesh(
      track(createHollowRingGeo(0.96, 0.72, 0.11, 0.018, detail)),
      roseCopperMat,
    );
    copperElement.add(copperHousing);

    const copperLensGeo = track(
      new THREE.SphereGeometry(0.96, 48, 24, 0, Math.PI * 2, 0, Math.PI * 0.25),
    );
    copperLensGeo.rotateX(Math.PI / 2);
    const copperLens = new THREE.Mesh(copperLensGeo, translucentCopperMat);
    copperLens.position.z = -0.68;
    copperElement.add(copperLens);

    const copperInnerTorus = new THREE.Mesh(
      track(new THREE.TorusGeometry(0.56, 0.022, 24, seg(192))),
      deepCopperMat,
    );
    copperInnerTorus.position.z = 0.04;
    copperElement.add(copperInnerTorus);

    // 6 Precision radial optical vanes inside the copper element
    const vaneGeo = track(new THREE.BoxGeometry(0.16, 0.018, 0.04));
    for (let i = 0; i < 6; i += 1) {
      const a = (i / 6) * Math.PI * 2;
      const vane = new THREE.Mesh(vaneGeo, roseCopperMat);
      vane.position.set(Math.cos(a) * 0.64, Math.sin(a) * 0.64, 0.02);
      vane.rotation.z = a;
      copperElement.add(vane);
    }
    root.add(copperElement);

    // ─── COMPONENT 5: Central Sensor Assembly ───
    const sensorAssembly = new THREE.Group();
    const sensorCarrier = new THREE.Mesh(
      track(new THREE.CylinderGeometry(0.86, 0.88, 0.14, seg(128))),
      darkAnodizedMat,
    );
    sensorCarrier.rotation.x = Math.PI / 2;
    sensorAssembly.add(sensorCarrier);

    const sensorDieTex = track(createSensorDieTexture());
    const sensorFaceMat = track(
      new THREE.MeshStandardMaterial({
        map: sensorDieTex,
        metalness: 0.65,
        roughness: 0.22,
        envMapIntensity: 1.7,
      }),
    );
    const sensorFace = new THREE.Mesh(
      track(new THREE.CircleGeometry(0.76, 48)),
      sensorFaceMat,
    );
    sensorFace.position.z = 0.075;
    sensorAssembly.add(sensorFace);

    const sensorBezel = new THREE.Mesh(
      track(new THREE.TorusGeometry(0.77, 0.024, 24, seg(192))),
      deepCopperMat,
    );
    sensorBezel.position.z = 0.075;
    sensorAssembly.add(sensorBezel);
    root.add(sensorAssembly);

    // ─── COMPONENT 6: Inner Mechanical Barrel ───
    const innerBarrel = new THREE.Group();
    const barrelTube = new THREE.Mesh(
      track(new THREE.CylinderGeometry(1.04, 1.06, 0.36, seg(128), 1, true)),
      graphiteMat,
    );
    barrelTube.rotation.x = Math.PI / 2;
    innerBarrel.add(barrelTube);

    // 3 Concentric helicoid precision focus ribs around inner barrel
    [-0.10, 0.0, 0.10].forEach((rz, idx) => {
      const rib = new THREE.Mesh(
        track(new THREE.TorusGeometry(1.065, 0.018, 24, seg(192))),
        idx === 1 ? roseCopperMat : titaniumMat,
      );
      rib.position.z = rz;
      innerBarrel.add(rib);
    });
    root.add(innerBarrel);

    // ─── COMPONENT 7: Outer Graphite Chassis ───
    const outerChassis = new THREE.Group();
    const chassisCylinder = new THREE.Mesh(
      track(new THREE.CylinderGeometry(1.24, 1.28, 0.54, seg(128))),
      graphiteMat,
    );
    chassisCylinder.rotation.x = Math.PI / 2;
    outerChassis.add(chassisCylinder);

    // Rear precision titanium bayonet flange
    const rearFlange = new THREE.Mesh(
      track(new THREE.CylinderGeometry(1.16, 1.12, 0.10, seg(128))),
      titaniumMat,
    );
    rearFlange.rotation.x = Math.PI / 2;
    rearFlange.position.z = -0.30;
    outerChassis.add(rearFlange);

    // Front chamfer collar on outer chassis
    const chassisCollar = new THREE.Mesh(
      track(new THREE.TorusGeometry(1.23, 0.032, 24, seg(192))),
      titaniumMat,
    );
    chassisCollar.position.z = 0.26;
    outerChassis.add(chassisCollar);

    // 16 Radial cooling flutes around outer chassis
    const fluteGeo = track(new THREE.BoxGeometry(0.055, 0.05, 0.36));
    for (let i = 0; i < 16; i += 1) {
      const a = (i / 16) * Math.PI * 2;
      const flute = new THREE.Mesh(fluteGeo, darkAnodizedMat);
      flute.position.set(Math.cos(a) * 1.24, Math.sin(a) * 1.24, -0.02);
      flute.rotation.z = a;
      outerChassis.add(flute);
    }

    // Twin machined rose-copper side calibration dials on outer chassis
    const topDial = createSideDial(0.22, 0.14, roseCopperMat, darkAnodizedMat, track, detail);
    topDial.position.set(0, 1.32, -0.02);
    outerChassis.add(topDial);

    const sideDial = createSideDial(0.24, 0.14, roseCopperMat, darkAnodizedMat, track, detail);
    sideDial.rotation.z = -Math.PI / 2;
    sideDial.position.set(1.32, 0, -0.02);
    outerChassis.add(sideDial);

    root.add(outerChassis);

    // Subtle pointer parallax (desktop only, never interferes with scroll progress)
    const pointer = { x: 0, y: 0 };
    const onPointerMove = (e) => {
      if (isMobile || !interactiveParallax) return;
      const rect = container.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      pointer.x = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
      pointer.y = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
    };
    const onPointerLeave = () => {
      pointer.x = 0;
      pointer.y = 0;
    };
    container.addEventListener('pointermove', onPointerMove);
    container.addEventListener('pointerleave', onPointerLeave);

    // Responsive ResizeObserver (1920px -> 360px, zero clipping)
    const updateSize = () => {
      if (!container) return;
      const w = container.clientWidth || 640;
      const h = container.clientHeight || 420;
      camera.aspect = w / h;
      camera.fov = w < 440 ? 40 : w < 640 ? 36 : 32;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };

    let resizeObserver = null;
    if (typeof ResizeObserver !== 'undefined') {
      resizeObserver = new ResizeObserver(updateSize);
      resizeObserver.observe(container);
    } else {
      window.addEventListener('resize', updateSize);
    }
    updateSize();

    // Pause WebGL render loop cleanly when offscreen
    let isVisible = true;
    let intersectionObserver = null;
    if (typeof IntersectionObserver !== 'undefined') {
      intersectionObserver = new IntersectionObserver(
        ([entry]) => {
          isVisible = Boolean(entry?.isIntersecting);
        },
        { threshold: 0.04 },
      );
      intersectionObserver.observe(container);
    }

    const getTargetProgress = () => {
      if (typeof fixedProgressRef.current === 'number') {
        return clamp01(fixedProgressRef.current);
      }
      if (progressRef && typeof progressRef.current === 'number') {
        return clamp01(progressRef.current);
      }
      return 0;
    };

    let smoothedP = getTargetProgress();
    let currPtrX = 0;
    let currPtrY = 0;
    let rafId = 0;
    let lastTime = performance.now();
    let elapsed = 0;

    const renderFrame = (dt) => {
      // Capture mode: progress is taken verbatim (no smoothing) so frames are deterministic.
      const cap = captureRef?.current;
      if (cap) {
        smoothedP = clamp01(cap.p ?? 0);
      } else {
        // Single frame-rate-independent exponential smoothing directly toward scroll progress
        const targetP = getTargetProgress();
        const alpha = 1 - Math.exp(-dt * 9.0);
        smoothedP += (targetP - smoothedP) * alpha;
      }

      currPtrX += (pointer.x - currPtrX) * (1 - Math.exp(-dt * 5.0));
      currPtrY += (pointer.y - currPtrY) * (1 - Math.exp(-dt * 5.0));

      const k = evaluateInstrumentKinematics(smoothedP);

      // Light sweep tied to scroll: highlights glide across the machined rings as the stages advance
      const sweep = 0.685 + (smoothedP - 0.5) * 0.9;
      keyLight.position.set(Math.sin(sweep) * 7.1, 6.0, Math.cos(sweep) * 7.1);
      copperRim.position.set(-4.2 - smoothedP * 1.2, 2.4 + Math.sin(smoothedP * Math.PI) * 0.8, 2.2);

      // Apply exact independent transforms to all 8 optical assemblies
      frontCover.position.z = k.frontCoverZ;
      retainingRing.position.z = k.retainingRingZ;
      retainingRing.rotation.z = k.dialAngle * 0.18;
      opticalGlass.position.z = k.opticalGlassZ;
      secondaryGlass.position.z = k.secondaryGlassZ;
      secondaryGlass.rotation.z = -k.dialAngle * 0.12;
      copperElement.position.z = k.copperElementZ;
      copperElement.rotation.z = -k.dialAngle * 0.25;
      sensorAssembly.position.z = k.sensorAssemblyZ;
      innerBarrel.position.z = k.innerBarrelZ;
      outerChassis.position.z = k.outerChassisZ;

      // Controlled internal rose-copper illumination during Scene 04–05
      internalCopperLight.position.z = k.copperElementZ + 0.1;
      internalCopperLight.intensity = k.copperGlow * 6.5;
      translucentCopperMat.emissiveIntensity = 0.15 + k.copperGlow * 0.75;

      // Physical rotation of side copper dials linked to scroll progress
      topDial.rotation.y = k.dialAngle;
      sideDial.rotation.x = k.dialAngle;

      // Controlled three-quarter perspective + subtle desktop pointer response
      root.rotation.y = k.yaw + (cap?.yaw ?? 0) + currPtrX * 0.16;
      if (cap) root.position.set(cap.x ?? 0, cap.y ?? 0, 0);
      else {
        elapsed += dt;
        root.position.y = Math.sin(elapsed * 0.9) * 0.022;
      }
      root.rotation.x = 0.08 + currPtrY * 0.08;

      camera.position.set(k.camX, k.camY, k.camZ);
      if (cap?.dolly) camera.position.multiplyScalar(1 - cap.dolly);
      camera.lookAt(0, 0, 0.12);

      renderer.render(scene, camera);
    };

    const animate = (now) => {
      rafId = requestAnimationFrame(animate);
      if (document.hidden || !isVisible) {
        lastTime = now;
        return;
      }
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;
      renderFrame(dt);
    };

    if (captureRef) {
      // Render one frame for `state` and return it as a PNG data URL (read in the same task as the draw).
      captureRef.current.grab = (state) => {
        Object.assign(captureRef.current, state);
        renderFrame(0.016);
        return renderer.domElement.toDataURL('image/png');
      };
    } else {
      rafId = requestAnimationFrame(animate);
    }

    return () => {
      cancelAnimationFrame(rafId);
      if (intersectionObserver) intersectionObserver.disconnect();
      if (resizeObserver) resizeObserver.disconnect();
      else window.removeEventListener('resize', updateSize);
      container.removeEventListener('pointermove', onPointerMove);
      container.removeEventListener('pointerleave', onPointerLeave);
      disposables.forEach((d) => {
        if (typeof d.dispose === 'function') d.dispose();
      });
      envTarget.dispose();
      renderer.dispose();
      if (renderer.domElement && renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [progressRef, interactiveParallax, captureRef]);

  if (fallbackMode) {
    return (
      <div className={`relative w-full h-full flex items-center justify-center overflow-hidden bg-[#0B0A0A] rounded-2xl ${className}`}>
        <img
          src={poster}
          alt="ProofyX Exploded Optical Forensic Instrument"
          className="w-full h-full object-contain opacity-95"
        />
      </div>
    );
  }

  return (
    <div
      ref={mountRef}
      className={`relative w-full h-full min-h-[280px] select-none ${className}`}
      aria-label="ProofyX scroll-controlled exploded 3D optical forensic instrument"
    />
  );
}
