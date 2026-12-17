/*
 * Interactive 3D WebGL Mascot Stage (Three.js, pinned 0.170.0)
 * Renders low-poly paper-printed 3D buddies using the exact template palette.
 * Pauses on off-screen / hidden tab and renders a clean still under reduced motion.
 */
import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js";

const PALETTE = {
  paper: 0xf8f2df,
  ink: 0x1e1a17,
  tomato: 0xe3402d,
  sun: 0xf2b632,
  sky: 0x8ec5e8,
};

function makeMat(hex, roughness = 0.65) {
  return new THREE.MeshStandardMaterial({
    color: hex,
    roughness,
    metalness: 0.05,
  });
}

function addOutline(mesh, scale = 1.06) {
  const edges = new THREE.EdgesGeometry(mesh.geometry, 25);
  const line = new THREE.LineSegments(
    edges,
    new THREE.LineBasicMaterial({ color: PALETTE.ink })
  );
  line.scale.setScalar(scale * 0.99);
  mesh.add(line);
  return mesh;
}

function box(w, h, d, color) {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), makeMat(color));
  return addOutline(mesh);
}

function buildBuddyMesh(name) {
  const group = new THREE.Group();

  if (name === "Professor Dino") {
    const body = box(1.25, 1.35, 1.1, PALETTE.sky);
    body.position.set(0, -0.15, 0);
    group.add(body);

    const belly = box(0.85, 0.95, 0.12, PALETTE.paper);
    belly.position.set(0, -0.2, 0.56);
    group.add(belly);

    const head = box(1.15, 0.85, 1.35, PALETTE.sky);
    head.position.set(0, 0.9, 0.2);
    group.add(head);

    const crest1 = box(0.24, 0.32, 0.24, PALETTE.tomato);
    crest1.position.set(0, 1.45, -0.05);
    const crest2 = box(0.2, 0.26, 0.2, PALETTE.sun);
    crest2.position.set(0, 1.28, -0.38);
    group.add(crest1, crest2);

    const eyeL = box(0.22, 0.22, 0.12, PALETTE.ink);
    eyeL.position.set(-0.32, 1.0, 0.86);
    const eyeR = box(0.22, 0.22, 0.12, PALETTE.ink);
    eyeR.position.set(0.32, 1.0, 0.86);
    group.add(eyeL, eyeR);

    const armL = box(0.24, 0.42, 0.24, PALETTE.sun);
    armL.position.set(-0.78, 0.1, 0.25);
    armL.rotation.z = 0.4;
    const armR = box(0.24, 0.42, 0.24, PALETTE.sun);
    armR.position.set(0.78, 0.1, 0.25);
    armR.rotation.z = -0.4;
    armL.name = "armL";
    armR.name = "armR";
    group.add(armL, armR);
  } else if (name === "Captain Sparkle") {
    const body = box(1.15, 1.25, 0.95, PALETTE.paper);
    body.position.set(0, -0.15, 0);
    group.add(body);

    const cape = box(1.22, 1.2, 0.16, PALETTE.tomato);
    cape.position.set(0, -0.18, -0.56);
    cape.rotation.x = 0.12;
    group.add(cape);

    const head = box(1.05, 0.95, 0.98, PALETTE.paper);
    head.position.set(0, 0.88, 0.05);
    group.add(head);

    const horn = addOutline(
      new THREE.Mesh(new THREE.ConeGeometry(0.18, 0.72, 6), makeMat(PALETTE.sun))
    );
    horn.position.set(0, 1.65, 0.18);
    group.add(horn);

    const visor = box(0.84, 0.26, 0.14, PALETTE.sky);
    visor.position.set(0, 0.94, 0.54);
    group.add(visor);

    const halo = addOutline(
      new THREE.Mesh(new THREE.TorusGeometry(0.88, 0.07, 8, 24), makeMat(PALETTE.sun))
    );
    halo.rotation.x = Math.PI / 2.4;
    halo.position.set(0, 0.45, 0);
    halo.name = "halo";
    group.add(halo);
  } else if (name === "Sir Ribbit") {
    const body = box(1.35, 1.05, 1.15, PALETTE.sun);
    body.position.set(0, -0.25, 0);
    group.add(body);

    const pad = addOutline(
      new THREE.Mesh(new THREE.CylinderGeometry(1.35, 1.35, 0.16, 12), makeMat(PALETTE.sky))
    );
    pad.position.set(0, -0.92, 0);
    group.add(pad);

    const eyeL = box(0.38, 0.38, 0.38, PALETTE.paper);
    eyeL.position.set(-0.42, 0.48, 0.32);
    const eyeR = box(0.38, 0.38, 0.38, PALETTE.paper);
    eyeR.position.set(0.42, 0.48, 0.32);
    const pupilL = box(0.16, 0.16, 0.08, PALETTE.ink);
    pupilL.position.set(-0.42, 0.48, 0.52);
    const pupilR = box(0.16, 0.16, 0.08, PALETTE.ink);
    pupilR.position.set(0.42, 0.48, 0.52);
    group.add(eyeL, eyeR, pupilL, pupilR);

    const hat = addOutline(
      new THREE.Mesh(new THREE.ConeGeometry(0.62, 1.05, 8), makeMat(PALETTE.tomato))
    );
    hat.position.set(0, 1.05, -0.05);
    hat.rotation.z = -0.12;
    group.add(hat);
  } else {
    // Beep-Boop Bob (Default Robot)
    const torso = box(1.3, 1.25, 0.95, PALETTE.sun);
    torso.position.set(0, -0.25, 0);
    group.add(torso);

    const dial = box(0.75, 0.5, 0.12, PALETTE.paper);
    dial.position.set(0, -0.25, 0.48);
    group.add(dial);

    const head = box(1.2, 0.95, 1.0, PALETTE.paper);
    head.position.set(0, 0.85, 0);
    group.add(head);

    const screen = box(0.92, 0.54, 0.12, PALETTE.sky);
    screen.position.set(0, 0.86, 0.51);
    group.add(screen);

    const eyeL = box(0.16, 0.18, 0.08, PALETTE.ink);
    eyeL.position.set(-0.22, 0.88, 0.58);
    const eyeR = box(0.16, 0.18, 0.08, PALETTE.ink);
    eyeR.position.set(0.22, 0.88, 0.58);
    group.add(eyeL, eyeR);

    const stem = box(0.1, 0.38, 0.1, PALETTE.ink);
    stem.position.set(0, 1.48, 0);
    const bulb = addOutline(
      new THREE.Mesh(new THREE.OctahedronGeometry(0.2, 0), makeMat(PALETTE.tomato))
    );
    bulb.position.set(0, 1.75, 0);
    bulb.name = "bulb";
    group.add(stem, bulb);

    const armL = box(0.26, 0.72, 0.26, PALETTE.tomato);
    armL.position.set(-0.85, -0.15, 0);
    armL.name = "armL";
    const armR = box(0.26, 0.72, 0.26, PALETTE.tomato);
    armR.position.set(0.85, -0.15, 0);
    armR.name = "armR";
    group.add(armL, armR);
  }

  return group;
}

export function initHeroScene(container) {
  if (!container) return null;

  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 50);
  camera.position.set(0, 0.65, 5.1);

  const hemi = new THREE.HemisphereLight(PALETTE.paper, PALETTE.ink, 1.25);
  scene.add(hemi);
  const key = new THREE.DirectionalLight(PALETTE.paper, 1.5);
  key.position.set(3.5, 5, 4);
  scene.add(key);
  const fill = new THREE.DirectionalLight(PALETTE.sky, 0.7);
  fill.position.set(-4, -1, 3);
  scene.add(fill);

  // Orbiting 3D paper-cut shapes (capped count on small viewports)
  const propsGroup = new THREE.Group();
  const shapeCount = window.innerWidth < 640 ? 3 : 6;
  const shapeColors = [PALETTE.tomato, PALETTE.sun, PALETTE.sky];
  const floaters = [];
  for (let i = 0; i < shapeCount; i += 1) {
    const geo =
      i % 2 === 0
        ? new THREE.OctahedronGeometry(0.22, 0)
        : new THREE.BoxGeometry(0.28, 0.28, 0.28);
    const mesh = addOutline(new THREE.Mesh(geo, makeMat(shapeColors[i % shapeColors.length])));
    const angle = (i / shapeCount) * Math.PI * 2;
    mesh.userData = {
      angle,
      radius: 2.0 + (i % 2) * 0.35,
      yOffset: (i % 3) * 0.45 - 0.35,
      speed: 0.45 + (i % 3) * 0.14,
    };
    propsGroup.add(mesh);
    floaters.push(mesh);
  }
  scene.add(propsGroup);

  let currentBuddyName = "Beep-Boop Bob";
  let buddyGroup = buildBuddyMesh(currentBuddyName);
  scene.add(buddyGroup);

  let targetRotY = -0.35;
  let targetRotX = 0.08;
  let rotY = -0.35;
  let rotX = 0.08;
  let isDragging = false;
  let lastX = 0;
  let lastY = 0;
  let isVisible = true;
  let rafId = 0;

  function resize() {
    const w = Math.max(container.clientWidth, 240);
    const h = Math.max(container.clientHeight, 260);
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }

  resize();
  const ro = new ResizeObserver(resize);
  ro.observe(container);

  container.addEventListener("pointerdown", (e) => {
    isDragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    container.setPointerCapture(e.pointerId);
  });

  container.addEventListener("pointermove", (e) => {
    if (isDragging) {
      targetRotY += (e.clientX - lastX) * 0.012;
      targetRotX = Math.max(-0.55, Math.min(0.6, targetRotX + (e.clientY - lastY) * 0.008));
      lastX = e.clientX;
      lastY = e.clientY;
      if (prefersReduced) renderOnce(0);
    } else if (!prefersReduced) {
      const rect = container.getBoundingClientRect();
      const nx = (e.clientX - rect.left) / rect.width - 0.5;
      const ny = (e.clientY - rect.top) / rect.height - 0.5;
      targetRotY = -0.25 + nx * 0.7;
      targetRotX = 0.08 + ny * 0.35;
    }
  });

  const endDrag = () => {
    isDragging = false;
  };
  container.addEventListener("pointerup", endDrag);
  container.addEventListener("pointercancel", endDrag);

  function renderOnce(elapsed) {
    rotY += (targetRotY - rotY) * 0.12;
    rotX += (targetRotX - rotX) * 0.12;
    buddyGroup.rotation.y = rotY + (prefersReduced ? 0 : Math.sin(elapsed * 0.7) * 0.12);
    buddyGroup.rotation.x = rotX;
    buddyGroup.position.y = prefersReduced ? 0 : Math.sin(elapsed * 1.9) * 0.1;

    const armL = buddyGroup.getObjectByName("armL");
    const armR = buddyGroup.getObjectByName("armR");
    const halo = buddyGroup.getObjectByName("halo");
    const bulb = buddyGroup.getObjectByName("bulb");
    if (!prefersReduced) {
      if (armL) armL.rotation.x = Math.sin(elapsed * 3.1) * 0.35;
      if (armR) armR.rotation.x = -Math.sin(elapsed * 3.1) * 0.35;
      if (halo) halo.rotation.z = elapsed * 0.9;
      if (bulb) bulb.rotation.y = elapsed * 2.2;
    }

    for (const f of floaters) {
      const a = f.userData.angle + (prefersReduced ? 0 : elapsed * f.userData.speed);
      f.position.set(
        Math.cos(a) * f.userData.radius,
        f.userData.yOffset + (prefersReduced ? 0 : Math.sin(a * 2) * 0.18),
        Math.sin(a) * (f.userData.radius * 0.55) - 0.5
      );
      if (!prefersReduced) {
        f.rotation.x += 0.01;
        f.rotation.y += 0.015;
      }
    }

    renderer.render(scene, camera);
  }

  const clock = new THREE.Clock();
  function loop() {
    if (!isVisible || document.hidden) {
      rafId = 0;
      return;
    }
    renderOnce(clock.getElapsedTime());
    rafId = requestAnimationFrame(loop);
  }

  function startLoop() {
    if (prefersReduced) {
      renderOnce(0);
      return;
    }
    if (!rafId && isVisible && !document.hidden) {
      rafId = requestAnimationFrame(loop);
    }
  }

  const io = new IntersectionObserver(
    (entries) => {
      isVisible = entries[0]?.isIntersecting ?? true;
      if (isVisible) startLoop();
      else if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    },
    { threshold: 0.05 }
  );
  io.observe(container);

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && isVisible) startLoop();
  });

  startLoop();

  return {
    setBuddy(name) {
      if (name === currentBuddyName) return;
      currentBuddyName = name;
      scene.remove(buddyGroup);
      buddyGroup = buildBuddyMesh(name);
      scene.add(buddyGroup);
      if (prefersReduced) renderOnce(0);
    },
  };
}
