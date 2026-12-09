import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';

/**
 * Photorealistic 3D ProofyX Optical Forensic Evidence Core (Three.js).
 *
 * Modeled directly after the ProofyX reference hardware films
 * (proofyx-forensic-core-hero-a.mp4 & proofyx-forensic-core-hero-b.mp4):
 * - Monolithic upright chamfered-octagon CNC-machined graphite & titanium body
 * - Stepped front optical bezel with 12 hex bolts & angled corner ventilation slots
 * - Deep multi-stepped circular cinema lens barrel, 10-blade mechanical iris,
 *   and curved clearcoated multi-element optical glass objective catching studio reflections
 * - Real 24-tooth knurled burnished-copper gear dials on the right flank & top crown
 *   that physically rotate as the instrument focuses
 * - 4 framed translucent optical glass evidence planes that glide forward along the
 *   lens optical Z-axis (no vertical rods) across all 6 workflow stages
 */

const STAGE_STATES = [
  // 01 — MEDIA INGESTION: Single plate glides inward toward lens mount
  {
    plateSpreadZ: 0.04,
    plateBaseZ: 0.96,
    ingestOffsetZ: 0.95,
    irisClosure: 0.14,
    scanOpacity: 0.0,
    correlateOpacity: 0.0,
    dialSpin: 0.0,
    camPos: [-1.55, 0.35, 5.15],
    lookAt: [0.05, 0.0, 0.15],
    bodyRotY: -0.34,
  },
  // 02 — MEDIA DECOMPOSITION: Evidence stack separates into 4 distinct optical planes
  {
    plateSpreadZ: 0.28,
    plateBaseZ: 1.05,
    ingestOffsetZ: 0.0,
    irisClosure: 0.24,
    scanOpacity: 0.1,
    correlateOpacity: 0.05,
    dialSpin: 0.6,
    camPos: [-2.15, 0.48, 5.25],
    lookAt: [0.0, 0.0, 0.45],
    bodyRotY: -0.22,
  },
  // 03 — LAYER SEPARATION: Dramatic exploded focal stack along optical Z-axis
  {
    plateSpreadZ: 0.56,
    plateBaseZ: 1.12,
    ingestOffsetZ: 0.0,
    irisClosure: 0.18,
    scanOpacity: 0.16,
    correlateOpacity: 0.12,
    dialSpin: 1.4,
    camPos: [-3.15, 0.72, 5.35],
    lookAt: [0.0, 0.0, 0.95],
    bodyRotY: -0.08,
  },
  // 04 — FORENSIC INSPECTION: Iris contracts, copper gears turn, copper scan plane sweeps layers
  {
    plateSpreadZ: 0.46,
    plateBaseZ: 1.15,
    ingestOffsetZ: 0.0,
    irisClosure: 0.62,
    scanOpacity: 0.95,
    correlateOpacity: 0.24,
    dialSpin: 2.6,
    camPos: [-2.65, 0.35, 4.95],
    lookAt: [0.0, 0.0, 0.85],
    bodyRotY: 0.10,
  },
  // 05 — EVIDENCE INTELLIGENCE: Plates converge tightly with champagne-gold alignment ring
  {
    plateSpreadZ: 0.18,
    plateBaseZ: 1.04,
    ingestOffsetZ: 0.0,
    irisClosure: 0.38,
    scanOpacity: 0.22,
    correlateOpacity: 0.88,
    dialSpin: 3.4,
    camPos: [-2.05, 0.42, 4.95],
    lookAt: [0.0, 0.0, 0.42],
    bodyRotY: -0.18,
  },
  // 06 — FINAL EVIDENCE REPORT: Plates lock back into core; hero 3/4 presentation of hardware
  {
    plateSpreadZ: 0.05,
    plateBaseZ: 0.94,
    ingestOffsetZ: 0.0,
    irisClosure: 0.26,
    scanOpacity: 0.04,
    correlateOpacity: 0.35,
    dialSpin: 4.0,
    camPos: [-1.75, 0.28, 4.95],
    lookAt: [0.05, 0.0, 0.15],
    bodyRotY: -0.38,
  },
];

/** Procedural studio softbox environment map tuned to match the reference product films */
function createCinemaStudioEnv(renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x090909);

  const panels = [];
  const addSoftbox = (colorHex, intensity, pos, rot, scale) => {
    const geo = new THREE.PlaneGeometry(1, 1);
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(colorHex).multiplyScalar(intensity),
      side: THREE.DoubleSide,
    });
    const m = new THREE.Mesh(geo, mat);
    m.position.set(...pos);
    m.rotation.set(...rot);
    m.scale.set(...scale);
    envScene.add(m);
    panels.push({ geo, mat });
  };

  // Large curved-feel overhead ivory softbox (gives crisp titanium top-bevel highlights)
  addSoftbox(0xf8f1e6, 4.2, [0.5, 7.5, 2.5], [Math.PI / 2, 0, 0], [11, 6.5, 1]);
  // Right-side warm burnished-copper reflector strip (lights the knurled copper gear dials)
  addSoftbox(0xe6a17a, 4.8, [7.2, 1.8, 2.2], [0, -Math.PI / 2, 0], [8, 5.2, 1]);
  // Front-left subtle cool-silver key strip (creates the iconic curved lens glass reflection)
  addSoftbox(0xece6dc, 3.4, [-5.8, 3.2, 5.5], [0, Math.PI / 3, 0], [3.2, 7.5, 1]);
  // Lower-right warm fill strip for lens bottom highlight
  addSoftbox(0xf2d198, 2.6, [4.2, -3.5, 5.5], [-Math.PI / 4, -Math.PI / 5, 0], [5.5, 2.2, 1]);
  // Rear rim strip to separate chamfered silhouette from obsidian backdrop
  addSoftbox(0xd89a7b, 3.0, [-3.0, 4.0, -7.0], [0, 0, 0], [9, 3.0, 1]);

  const rt = pmrem.fromScene(envScene, 0.03);
  panels.forEach(({ geo, mat }) => {
    geo.dispose();
    mat.dispose();
  });
  pmrem.dispose();
  return rt;
}

/** Procedural brushed CNC metal grain texture (roughness + subtle bump feel) */
function createBrushedMetalTexture() {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.fillStyle = '#808080';
  ctx.fillRect(0, 0, 256, 256);

  for (let y = 0; y < 256; y += 1) {
    const shade = 112 + ((y * 37) % 34);
    ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
    ctx.fillRect(0, y, 256, 1);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  return tex;
}

/** Procedural optical reticle & waveform markings for the 4 translucent evidence plates */
function createEvidencePlateTexture(accentHex, variantIndex) {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.clearRect(0, 0, 512, 512);

  // Smoked translucent tint
  ctx.fillStyle = 'rgba(20, 19, 18, 0.42)';
  ctx.fillRect(0, 0, 512, 512);

  // Subtle concentric calibration circles
  ctx.strokeStyle = accentHex;
  ctx.globalAlpha = 0.48;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.arc(256, 256, 148, 0, Math.PI * 2);
  ctx.stroke();

  ctx.setLineDash([8, 10]);
  ctx.globalAlpha = 0.34;
  ctx.beginPath();
  ctx.arc(256, 256, 196, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);

  // Variant-specific forensic visual motif (pure geometry — no fake text)
  ctx.globalAlpha = 0.65;
  ctx.strokeStyle = accentHex;
  if (variantIndex === 0) {
    // Spatial face/grid registration crosshairs
    ctx.lineWidth = 1.2;
    for (let i = 112; i <= 400; i += 48) {
      ctx.beginPath();
      ctx.moveTo(i, 112);
      ctx.lineTo(i, 400);
      ctx.moveTo(112, i);
      ctx.lineTo(400, i);
      ctx.stroke();
    }
  } else if (variantIndex === 1) {
    // Temporal keyframe bracket bars
    ctx.lineWidth = 2.0;
    for (let i = 0; i < 6; i += 1) {
      const y = 136 + i * 48;
      ctx.strokeRect(128, y, 256, 24);
    }
  } else if (variantIndex === 2) {
    // Acoustic harmonic waveform trace
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (let x = 96; x <= 416; x += 4) {
      const t = (x - 256) / 160;
      const env = Math.exp(-t * t * 3.2);
      const y = 256 + Math.sin(x * 0.11) * 76 * env + Math.cos(x * 0.23) * 28 * env;
      if (x === 96) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  } else {
    // Cryptographic seal emblem + structured dossier lines
    ctx.lineWidth = 2.0;
    for (let i = 0; i < 5; i += 1) {
      ctx.beginPath();
      ctx.moveTo(136, 152 + i * 38);
      ctx.lineTo(376 - (i % 2) * 56, 152 + i * 38);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(348, 348, 34, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Precision corner viewfinder ticks
  ctx.globalAlpha = 0.85;
  ctx.lineWidth = 2.8;
  const b = 34;
  const m = 24;
  [
    [m, m, 1, 1],
    [512 - m, m, -1, 1],
    [m, 512 - m, 1, -1],
    [512 - m, 512 - m, -1, -1],
  ].forEach(([cx, cy, sx, sy]) => {
    ctx.beginPath();
    ctx.moveTo(cx, cy + sy * b);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx + sx * b, cy);
    ctx.stroke();
  });

  const tex = new THREE.CanvasTexture(canvas);
  tex.anisotropy = 4;
  return tex;
}

/** Build chamfered octagonal shape in XY plane (upright cinema core silhouette) */
function createOctagonXY(w, h, chamfer) {
  const hw = w / 2;
  const hh = h / 2;
  const c = chamfer;
  const s = new THREE.Shape();
  s.moveTo(-hw + c, -hh);
  s.lineTo(hw - c, -hh);
  s.lineTo(hw, -hh + c);
  s.lineTo(hw, hh - c);
  s.lineTo(hw - c, hh);
  s.lineTo(-hw + c, hh);
  s.lineTo(-hw, hh - c);
  s.lineTo(-hw, -hh + c);
  s.closePath();
  return s;
}

/** Build a real knurled burnished-copper gear dial matching the reference video flanks */
function createKnurledCopperDial(radius, thickness, teethCount, copperMat, darkMat, track) {
  const group = new THREE.Group();

  // Main cylindrical drum
  const drum = new THREE.Mesh(
    track(new THREE.CylinderGeometry(radius, radius, thickness, 36)),
    copperMat,
  );
  group.add(drum);

  // Beveled dark-steel center hub
  const hub = new THREE.Mesh(
    track(new THREE.CylinderGeometry(radius * 0.56, radius * 0.62, thickness + 0.04, 24)),
    darkMat,
  );
  group.add(hub);

  const innerCopperRing = new THREE.Mesh(
    track(new THREE.TorusGeometry(radius * 0.42, 0.016, 12, 32)),
    copperMat,
  );
  innerCopperRing.rotation.x = Math.PI / 2;
  innerCopperRing.position.y = thickness / 2 + 0.02;
  group.add(innerCopperRing);

  // Radially arrayed machined gear teeth
  const toothGeo = track(new THREE.BoxGeometry(0.036, thickness * 0.88, 0.055));
  for (let i = 0; i < teethCount; i += 1) {
    const a = (i / teethCount) * Math.PI * 2;
    const tooth = new THREE.Mesh(toothGeo, copperMat);
    tooth.position.set(Math.cos(a) * (radius + 0.012), 0, Math.sin(a) * (radius + 0.012));
    tooth.rotation.y = -a;
    group.add(tooth);
  }

  return group;
}

export default function OpticalInstrument3D({
  activeStage = 0,
  poster = '/media/proofyx/posters/hero-instrument-2571bd8c.jpg',
}) {
  const mountRef = useRef(null);
  const stageRef = useRef(activeStage);
  const [fallbackMode, setFallbackMode] = useState(false);

  useEffect(() => {
    stageRef.current = activeStage;
  }, [activeStage]);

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
    const width = container.clientWidth || 620;
    const height = container.clientHeight || 380;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isMobile ? 1.5 : 2));
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.24;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const envTarget = createCinemaStudioEnv(renderer);
    scene.environment = envTarget.texture;

    const camera = new THREE.PerspectiveCamera(32, width / height, 0.1, 50);
    const initCfg = STAGE_STATES[stageRef.current] || STAGE_STATES[0];
    camera.position.set(...initCfg.camPos);
    camera.lookAt(...initCfg.lookAt);

    // Physical cinema product lighting
    const hemi = new THREE.HemisphereLight(0xf6efe4, 0x151311, 0.55);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff4e4, 2.6);
    keyLight.position.set(3.5, 5.5, 6.2);
    scene.add(keyLight);

    const copperSideLight = new THREE.PointLight(0xe59d78, 5.4, 15, 1.4);
    copperSideLight.position.set(4.5, 1.2, 2.4);
    scene.add(copperSideLight);

    const rimLight = new THREE.PointLight(0xf0c980, 3.8, 16, 1.4);
    rimLight.position.set(-4.2, 2.8, -2.5);
    scene.add(rimLight);

    // Resource tracking for clean disposal
    const disposables = [];
    const track = (obj) => {
      if (obj) disposables.push(obj);
      return obj;
    };

    const brushedTex = track(createBrushedMetalTexture());

    // PBR Materials matching the brushed titanium, matte graphite & machined copper in Videos A & B
    const matteGraphiteMat = track(
      new THREE.MeshStandardMaterial({
        color: 0x262524,
        metalness: 0.78,
        roughness: 0.36,
        roughnessMap: brushedTex,
        envMapIntensity: 1.4,
      }),
    );

    const brushedTitaniumMat = track(
      new THREE.MeshStandardMaterial({
        color: 0x6f6a64,
        metalness: 0.88,
        roughness: 0.28,
        roughnessMap: brushedTex,
        envMapIntensity: 1.65,
      }),
    );

    const darkBaffleMat = track(
      new THREE.MeshStandardMaterial({
        color: 0x141313,
        metalness: 0.65,
        roughness: 0.42,
        envMapIntensity: 1.0,
      }),
    );

    const machinedCopperMat = track(
      new THREE.MeshStandardMaterial({
        color: 0xd48b69,
        metalness: 0.92,
        roughness: 0.24,
        envMapIntensity: 1.75,
      }),
    );

    const champagneGoldMat = track(
      new THREE.MeshStandardMaterial({
        color: 0xe5b45b,
        metalness: 0.90,
        roughness: 0.22,
        envMapIntensity: 1.65,
      }),
    );

    const boltSteelMat = track(
      new THREE.MeshStandardMaterial({
        color: 0x9b958e,
        metalness: 0.92,
        roughness: 0.20,
        envMapIntensity: 1.8,
      }),
    );

    const root = new THREE.Group();
    scene.add(root);

    // ─── 1. Upright Monolithic Chamfered-Octagon Optical Housing (matches Video A & B) ───
    const housingGroup = new THREE.Group();
    root.add(housingGroup);

    // Main deep matte-graphite chassis block
    const bodyShape = createOctagonXY(2.35, 2.35, 0.42);
    const bodyGeo = track(
      new THREE.ExtrudeGeometry(bodyShape, {
        depth: 1.28,
        bevelEnabled: true,
        bevelThickness: 0.08,
        bevelSize: 0.075,
        bevelSegments: 4,
      }),
    );
    bodyGeo.translate(0, 0, -0.78);
    const bodyMesh = new THREE.Mesh(bodyGeo, matteGraphiteMat);
    housingGroup.add(bodyMesh);

    // Front brushed-titanium CNC armor frame with circular lens cutout
    const frontFrameShape = createOctagonXY(2.26, 2.26, 0.39);
    const lensHole = new THREE.Path();
    lensHole.absarc(0, 0, 0.88, 0, Math.PI * 2, true);
    frontFrameShape.holes.push(lensHole);

    const frontFrameGeo = track(
      new THREE.ExtrudeGeometry(frontFrameShape, {
        depth: 0.14,
        bevelEnabled: true,
        bevelThickness: 0.032,
        bevelSize: 0.028,
        bevelSegments: 3,
      }),
    );
    frontFrameGeo.translate(0, 0, 0.50);
    const frontFrameMesh = new THREE.Mesh(frontFrameGeo, brushedTitaniumMat);
    housingGroup.add(frontFrameMesh);

    // 12 Recessed Hex Perimeter Fastener Bolts around the front titanium bezel
    const boltRingGeo = track(new THREE.CylinderGeometry(0.044, 0.044, 0.03, 12));
    const boltSocketGeo = track(new THREE.CylinderGeometry(0.022, 0.022, 0.036, 6));
    const boltPositions = [
      [-0.78, 1.04],
      [-0.56, 1.04],
      [0.56, 1.04],
      [0.78, 1.04],
      [-0.78, -1.04],
      [0.78, -1.04],
      [-1.04, 0.58],
      [-1.04, -0.58],
      [1.04, 0.58],
      [1.04, -0.58],
      [-0.64, 0.64],
      [0.64, 0.64],
    ];
    boltPositions.forEach(([bx, by]) => {
      const bolt = new THREE.Group();
      const head = new THREE.Mesh(boltRingGeo, boltSteelMat);
      head.rotation.x = Math.PI / 2;
      const socket = new THREE.Mesh(boltSocketGeo, darkBaffleMat);
      socket.rotation.x = Math.PI / 2;
      socket.position.z = 0.004;
      bolt.add(head, socket);
      bolt.position.set(bx, by, 0.665);
      housingGroup.add(bolt);
    });

    // Angled CNC corner ventilation slots (all 4 corners, matching reference video)
    const slotGeo = track(new THREE.BoxGeometry(0.32, 0.055, 0.04));
    [
      [-0.82, 0.82, Math.PI / 4],
      [0.82, 0.82, -Math.PI / 4],
      [-0.82, -0.82, -Math.PI / 4],
      [0.82, -0.82, Math.PI / 4],
    ].forEach(([sx, sy, rot]) => {
      [-0.075, 0.075].forEach((offset) => {
        const slot = new THREE.Mesh(slotGeo, darkBaffleMat);
        slot.position.set(
          sx + Math.cos(rot + Math.PI / 2) * offset,
          sy + Math.sin(rot + Math.PI / 2) * offset,
          0.66,
        );
        slot.rotation.z = rot;
        housingGroup.add(slot);
      });
    });

    // ─── 2. Right-Flank & Top Knurled Burnished-Copper Gear Dials (animated!) ───
    const animatedDials = [];

    // Upper-right & lower-right massive knurled copper gear dials (signature detail from Video A & B)
    [0.58, -0.58].forEach((dy) => {
      const dial = createKnurledCopperDial(0.29, 0.17, 22, machinedCopperMat, darkBaffleMat, track);
      dial.rotation.z = -Math.PI / 2;
      dial.position.set(1.27, dy, -0.08);
      housingGroup.add(dial);
      animatedDials.push({ dial, axis: 'x', dir: dy > 0 ? 1 : -1 });
    });

    // Center right bolted mounting lug plate with recessed hex port
    const sideMountPlate = new THREE.Mesh(
      track(new THREE.BoxGeometry(0.14, 0.62, 0.56)),
      matteGraphiteMat,
    );
    sideMountPlate.position.set(1.26, 0, -0.08);
    housingGroup.add(sideMountPlate);

    const sidePortRing = new THREE.Mesh(
      track(new THREE.TorusGeometry(0.11, 0.025, 14, 28)),
      brushedTitaniumMat,
    );
    sidePortRing.rotation.y = Math.PI / 2;
    sidePortRing.position.set(1.335, 0, -0.08);
    housingGroup.add(sidePortRing);

    // Front-right secondary copper focus thumbwheel peeking beside lens barrel
    const thumbDial = createKnurledCopperDial(0.18, 0.14, 24, machinedCopperMat, darkBaffleMat, track);
    thumbDial.rotation.z = -Math.PI / 2;
    thumbDial.position.set(0.95, 0.02, 0.54);
    housingGroup.add(thumbDial);
    animatedDials.push({ dial: thumbDial, axis: 'x', dir: 1.4 });

    // Top crown knurled copper dial + twin top armor rails
    const topDial = createKnurledCopperDial(0.24, 0.16, 24, machinedCopperMat, darkBaffleMat, track);
    topDial.position.set(0, 1.27, 0.06);
    housingGroup.add(topDial);
    animatedDials.push({ dial: topDial, axis: 'y', dir: 1.1 });

    [-0.58, 0.58].forEach((rx) => {
      const topRail = new THREE.Mesh(
        track(new THREE.BoxGeometry(0.42, 0.10, 0.92)),
        brushedTitaniumMat,
      );
      topRail.position.set(rx, 1.24, -0.10);
      housingGroup.add(topRail);
    });

    // Bottom knurled copper leveling dial
    const bottomDial = createKnurledCopperDial(0.22, 0.12, 20, machinedCopperMat, darkBaffleMat, track);
    bottomDial.position.set(0, -1.25, 0.08);
    housingGroup.add(bottomDial);

    // ─── 3. Multi-Stepped Circular Optical Lens Barrel + 10-Blade Iris + Convex Glass ───
    const lensGroup = new THREE.Group();
    lensGroup.position.z = 0.52;
    root.add(lensGroup);

    // Outer stepped brushed-titanium lens collar
    const outerBarrel = new THREE.Mesh(
      track(new THREE.CylinderGeometry(0.93, 0.97, 0.34, 64, 1, true)),
      brushedTitaniumMat,
    );
    outerBarrel.rotation.x = Math.PI / 2;
    outerBarrel.position.z = 0.15;
    lensGroup.add(outerBarrel);

    // Front chamfered lens rim torus
    const frontRim = new THREE.Mesh(
      track(new THREE.TorusGeometry(0.92, 0.045, 22, 72)),
      brushedTitaniumMat,
    );
    frontRim.position.z = 0.31;
    lensGroup.add(frontRim);

    // Inner matte-black stepped concentric baffle rings (gives deep cinema-lens interior!)
    [
      { r: 0.85, z: 0.25, mat: darkBaffleMat },
      { r: 0.77, z: 0.18, mat: matteGraphiteMat },
      { r: 0.68, z: 0.10, mat: darkBaffleMat },
      { r: 0.59, z: 0.02, mat: machinedCopperMat },
    ].forEach(({ r, z, mat }) => {
      const baffle = new THREE.Mesh(track(new THREE.TorusGeometry(r, 0.032, 16, 64)), mat);
      baffle.position.z = z;
      lensGroup.add(baffle);
    });

    // Deep dark optical chamber backing behind iris
    const chamberBack = new THREE.Mesh(
      track(new THREE.CircleGeometry(0.84, 48)),
      darkBaffleMat,
    );
    chamberBack.position.z = -0.14;
    lensGroup.add(chamberBack);

    // 10 Articulated Mechanical Aperture Iris Blades
    const irisBlades = [];
    const bladeGeo = track(new THREE.BoxGeometry(0.46, 0.20, 0.014));
    for (let i = 0; i < 10; i += 1) {
      const pivot = new THREE.Group();
      const angle = (i / 10) * Math.PI * 2;
      pivot.position.set(Math.cos(angle) * 0.62, Math.sin(angle) * 0.62, -0.02);
      pivot.rotation.z = angle;
      const blade = new THREE.Mesh(bladeGeo, matteGraphiteMat);
      blade.position.set(-0.17, 0.09, 0);
      pivot.add(blade);
      lensGroup.add(pivot);
      irisBlades.push({ pivot, baseAngle: angle });
    }

    // Deep Glossy Multi-Coated Curved Optical Glass Objective Element
    const glassObjectiveMat = track(
      new THREE.MeshPhysicalMaterial({
        color: 0x0d1117,
        metalness: 0.04,
        roughness: 0.03,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
        ior: 1.54,
        reflectivity: 1.0,
        transparent: true,
        opacity: 0.58,
        envMapIntensity: 2.6,
      }),
    );
    const objectiveGeo = track(
      new THREE.SphereGeometry(1.18, 56, 28, 0, Math.PI * 2, 0, Math.PI * 0.28),
    );
    objectiveGeo.rotateX(Math.PI / 2);
    const objectiveLens = new THREE.Mesh(objectiveGeo, glassObjectiveMat);
    objectiveLens.position.z = -0.82;
    lensGroup.add(objectiveLens);

    // Subtle secondary internal glass doublet reflection element
    const innerGlass = new THREE.Mesh(
      track(new THREE.CircleGeometry(0.44, 48)),
      track(
        new THREE.MeshPhysicalMaterial({
          color: 0x1b2029,
          metalness: 0.1,
          roughness: 0.05,
          clearcoat: 1.0,
          transparent: true,
          opacity: 0.42,
          envMapIntensity: 2.0,
        }),
      ),
    );
    innerGlass.position.z = -0.08;
    lensGroup.add(innerGlass);

    // ─── 4. Four Framed Translucent Smoked-Glass Evidence Planes (Optical Z-Axis Stack) ───
    const plateSpecs = [
      { accent: '#D89A7B', frameMat: brushedTitaniumMat },
      { accent: '#E5B45B', frameMat: machinedCopperMat },
      { accent: '#F3EEE5', frameMat: brushedTitaniumMat },
      { accent: '#E5B45B', frameMat: champagneGoldMat },
    ];

    const plateSize = 1.62;
    const plates = plateSpecs.map((spec, idx) => {
      const pGroup = new THREE.Group();
      const tex = track(createEvidencePlateTexture(spec.accent, idx));
      const plateGlassMat = track(
        new THREE.MeshPhysicalMaterial({
          color: 0x1c1a19,
          map: tex,
          metalness: 0.12,
          roughness: 0.10,
          clearcoat: 0.9,
          transparent: true,
          opacity: 0.78,
          envMapIntensity: 1.5,
          side: THREE.DoubleSide,
        }),
      );
      const pane = new THREE.Mesh(
        track(new THREE.PlaneGeometry(plateSize - 0.06, plateSize - 0.06)),
        plateGlassMat,
      );
      pGroup.add(pane);

      // Precision thin chamfered metallic perimeter frame (4 rails)
      const railT = 0.026;
      const railD = 0.028;
      const topBar = new THREE.Mesh(
        track(new THREE.BoxGeometry(plateSize, railT, railD)),
        spec.frameMat,
      );
      topBar.position.y = plateSize / 2 - railT / 2;
      const botBar = topBar.clone();
      botBar.position.y = -plateSize / 2 + railT / 2;

      const leftBar = new THREE.Mesh(
        track(new THREE.BoxGeometry(railT, plateSize - railT * 2, railD)),
        spec.frameMat,
      );
      leftBar.position.x = -plateSize / 2 + railT / 2;
      const rightBar = leftBar.clone();
      rightBar.position.x = plateSize / 2 - railT / 2;

      pGroup.add(topBar, botBar, leftBar, rightBar);
      root.add(pGroup);
      return { group: pGroup, mat: plateGlassMat };
    });

    // ─── 5. Stage 04 Copper Optical Scanning Ring & Stage 05 Champagne Alignment Ring ───
    const scanRingMat = track(
      new THREE.MeshBasicMaterial({
        color: 0xe5b45b,
        transparent: true,
        opacity: 0.0,
      }),
    );
    const scanRing = new THREE.Mesh(
      track(new THREE.TorusGeometry(1.12, 0.014, 14, 72)),
      scanRingMat,
    );
    root.add(scanRing);

    const scanGlowMat = track(
      new THREE.MeshBasicMaterial({
        color: 0xd89a7b,
        transparent: true,
        opacity: 0.0,
        side: THREE.DoubleSide,
      }),
    );
    const scanGlowPlane = new THREE.Mesh(
      track(new THREE.CircleGeometry(1.10, 64)),
      scanGlowMat,
    );
    root.add(scanGlowPlane);

    const correlateRingMat = track(
      new THREE.MeshBasicMaterial({
        color: 0xe5b45b,
        transparent: true,
        opacity: 0.0,
      }),
    );
    const correlateRing = new THREE.Mesh(
      track(new THREE.TorusGeometry(1.18, 0.014, 14, 72)),
      correlateRingMat,
    );
    correlateRing.position.z = 1.25;
    root.add(correlateRing);

    // Subtle desktop pointer parallax
    const pointer = { x: 0, y: 0 };
    const onPointerMove = (e) => {
      if (isMobile) return;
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

    // Responsive ResizeObserver
    const updateSize = () => {
      if (!container) return;
      const w = container.clientWidth || 620;
      const h = container.clientHeight || 380;
      camera.aspect = w / h;
      camera.fov = w < 440 ? 40 : 32;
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

    // Pause cleanly when offscreen
    let isVisible = true;
    let intersectionObserver = null;
    if (typeof IntersectionObserver !== 'undefined') {
      intersectionObserver = new IntersectionObserver(
        ([entry]) => {
          isVisible = Boolean(entry?.isIntersecting);
        },
        { threshold: 0.05 },
      );
      intersectionObserver.observe(container);
    }

    // Persistent damped state across all 6 stages
    const curr = {
      plateSpreadZ: initCfg.plateSpreadZ,
      plateBaseZ: initCfg.plateBaseZ,
      ingestOffsetZ: initCfg.ingestOffsetZ,
      irisClosure: initCfg.irisClosure,
      scanOpacity: initCfg.scanOpacity,
      correlateOpacity: initCfg.correlateOpacity,
      dialSpin: initCfg.dialSpin,
      camX: initCfg.camPos[0],
      camY: initCfg.camPos[1],
      camZ: initCfg.camPos[2],
      lookX: initCfg.lookAt[0],
      lookY: initCfg.lookAt[1],
      lookZ: initCfg.lookAt[2],
      rotY: initCfg.bodyRotY,
    };

    let rafId = 0;
    let elapsed = 0;
    let lastTime = performance.now();

    const animate = (now) => {
      rafId = requestAnimationFrame(animate);
      if (document.hidden || !isVisible) {
        lastTime = now;
        return;
      }

      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;
      elapsed += dt;

      const target = STAGE_STATES[stageRef.current] || STAGE_STATES[0];
      const damp = 1 - Math.exp(-dt * 4.4);

      curr.plateSpreadZ += (target.plateSpreadZ - curr.plateSpreadZ) * damp;
      curr.plateBaseZ += (target.plateBaseZ - curr.plateBaseZ) * damp;
      curr.ingestOffsetZ += (target.ingestOffsetZ - curr.ingestOffsetZ) * damp;
      curr.irisClosure += (target.irisClosure - curr.irisClosure) * damp;
      curr.scanOpacity += (target.scanOpacity - curr.scanOpacity) * damp;
      curr.correlateOpacity += (target.correlateOpacity - curr.correlateOpacity) * damp;
      curr.dialSpin += (target.dialSpin - curr.dialSpin) * damp;

      curr.camX += (target.camPos[0] - curr.camX) * damp;
      curr.camY += (target.camPos[1] - curr.camY) * damp;
      curr.camZ += (target.camPos[2] - curr.camZ) * damp;
      curr.lookX += (target.lookAt[0] - curr.lookX) * damp;
      curr.lookY += (target.lookAt[1] - curr.lookY) * damp;
      curr.lookZ += (target.lookAt[2] - curr.lookZ) * damp;

      // 1. Animate the 4 framed optical evidence planes forward along the lens optical Z-axis
      const showStack = stageRef.current >= 1 && stageRef.current <= 4;
      plates.forEach(({ group, mat }, idx) => {
        const isFrontPlate = idx === plates.length - 1;
        const zPos = curr.plateBaseZ + idx * curr.plateSpreadZ + (isFrontPlate ? curr.ingestOffsetZ : 0);
        group.position.z = zPos;
        group.position.y = Math.sin(elapsed * 1.1 + idx * 0.8) * 0.012;

        // Keep back plates subtle during Stage 01 & 06 so the physical cinema lens dominates
        const targetOpacity = isFrontPlate ? (stageRef.current === 5 ? 0.55 : 0.76) : showStack ? 0.72 : 0.12;
        mat.opacity += (targetOpacity - mat.opacity) * damp;
      });

      // 2. Articulate 10-blade iris & physically turn knurled copper gear dials
      irisBlades.forEach(({ pivot, baseAngle }) => {
        pivot.rotation.z = baseAngle + curr.irisClosure * 0.56;
      });

      animatedDials.forEach(({ dial, axis, dir }) => {
        dial.rotation[axis] = (axis === 'x' ? 0 : 0) + curr.dialSpin * dir;
      });

      // 3. Stage 04 copper optical scanning ring sweep along Z-axis across all separated plates
      const minZ = curr.plateBaseZ - 0.1;
      const maxZ = curr.plateBaseZ + 3 * curr.plateSpreadZ + 0.15;
      const sweepZ = minZ + ((Math.sin(elapsed * 2.0) + 1) * 0.5) * Math.max(0.35, maxZ - minZ);
      scanRing.position.z = sweepZ;
      scanGlowPlane.position.z = sweepZ;
      scanRingMat.opacity = curr.scanOpacity * 0.82;
      scanGlowMat.opacity = curr.scanOpacity * 0.12;

      // 4. Stage 05 champagne-gold alignment ring
      correlateRing.position.z = curr.plateBaseZ + 1.5 * curr.plateSpreadZ;
      correlateRing.rotation.z = elapsed * 0.35;
      correlateRingMat.opacity = curr.correlateOpacity * 0.65;

      // 5. Restrained three-quarter body turn + subtle cursor parallax
      const targetRotY = target.bodyRotY + Math.sin(elapsed * 0.35) * 0.06 + pointer.x * 0.22;
      curr.rotY += (targetRotY - curr.rotY) * damp;
      root.rotation.y = curr.rotY;
      root.rotation.x += (pointer.y * 0.10 - root.rotation.x) * damp;

      // 6. Smooth camera framing
      camera.position.set(curr.camX, curr.camY, curr.camZ);
      camera.lookAt(curr.lookX, curr.lookY, curr.lookZ);

      renderer.render(scene, camera);
    };

    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      if (intersectionObserver) intersectionObserver.disconnect();
      if (resizeObserver) resizeObserver.disconnect();
      else window.removeEventListener('resize', updateSize);
      container.removeEventListener('pointermove', onPointerMove);
      container.removeEventListener('pointerleave', onPointerLeave);
      disposables.forEach((item) => {
        if (typeof item.dispose === 'function') item.dispose();
      });
      envTarget.dispose();
      renderer.dispose();
      if (renderer.domElement && renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  if (fallbackMode) {
    return (
      <div className="relative w-full h-full flex items-center justify-center overflow-hidden">
        <img
          src={poster}
          alt="ProofyX Precision Optical Forensic Evidence Core"
          className="w-full h-full object-cover object-[70%_50%] opacity-90 rounded-xl"
        />
      </div>
    );
  }

  return (
    <div
      ref={mountRef}
      className="relative w-full h-full min-h-[280px] select-none"
      aria-label={`Interactive 3D ProofyX Optical Forensic Evidence Core — Stage ${activeStage + 1}`}
    />
  );
}
