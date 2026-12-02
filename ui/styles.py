"""
Futuristic 3D Anatomical Design System for CXR-Findings-AI.
- Palette: Deep black, midnight navy, charcoal, electric blue, icy cyan, subtle violet.
- One shared full-viewport persistent Three.js 3D anatomical bone background.
- Zero green/emerald accents.
"""

CUSTOM_HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
<script>
(function () {
  function initGlobal3DAnatomy() {
    if (document.getElementById("cxr-global-3d-bg")) return;
    if (typeof THREE === "undefined") {
      setTimeout(initGlobal3DAnatomy, 200);
      return;
    }

    const bgHost = document.createElement("div");
    bgHost.id = "cxr-global-3d-bg";
    document.body.prepend(bgHost);

    const scrim = document.createElement("div");
    scrim.id = "cxr-bg-scrim";
    document.body.insertBefore(scrim, bgHost.nextSibling);

    const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: "high-performance",
      });
    } catch (err) {
      bgHost.classList.add("cxr-webgl-fallback");
      return;
    }

    const getSize = () => ({
      w: window.innerWidth || 1280,
      h: window.innerHeight || 800,
    });
    const { w, h } = getSize();
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.setSize(w, h);
    renderer.setClearColor(0x02040a, 1);
    bgHost.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x030712, 0.042);

    const camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 120);
    camera.position.set(0, 0, 14);

    // Cinematic electric-blue, icy-cyan, and subtle-violet lighting
    scene.add(new THREE.AmbientLight(0x111c38, 1.15));

    const keyBlue = new THREE.DirectionalLight(0x3b82f6, 2.4);
    keyBlue.position.set(8, 10, 8);
    scene.add(keyBlue);

    const rimCyan = new THREE.PointLight(0x22d3ee, 3.6, 40);
    rimCyan.position.set(-9, 5, 6);
    scene.add(rimCyan);

    const rimViolet = new THREE.PointLight(0x8b5cf6, 3.2, 42);
    rimViolet.position.set(9, -6, -4);
    scene.add(rimViolet);

    const boneMat = new THREE.MeshPhysicalMaterial({
      color: 0xcbe4ff,
      emissive: 0x0f2557,
      emissiveIntensity: 0.45,
      roughness: 0.36,
      metalness: 0.18,
      clearcoat: 0.35,
      clearcoatRoughness: 0.3,
      transparent: true,
      opacity: 0.62,
    });

    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.12,
    });

    const jointMat = new THREE.MeshPhysicalMaterial({
      color: 0xa5b4fc,
      emissive: 0x311068,
      emissiveIntensity: 0.45,
      roughness: 0.28,
      metalness: 0.25,
      transparent: true,
      opacity: 0.55,
    });

    // 1. Human Rib Cage
    function buildRibCage() {
      const g = new THREE.Group();
      for (let i = 0; i < 10; i++) {
        const y = 0.72 - i * 0.16;
        const v = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.10, 0.11, 10), boneMat);
        v.position.set(0, y, -0.45);
        g.add(v);
      }
      const sternum = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.92, 0.06), boneMat);
      sternum.position.set(0, 0.12, 0.48);
      g.add(sternum);

      for (let i = 0; i < 9; i++) {
        const t = i / 8;
        const y = 0.75 - t * 1.42;
        const rx = 0.44 + Math.sin(t * Math.PI * 0.85) * 0.44;
        const rz = 0.36 + Math.sin(t * Math.PI * 0.85) * 0.20;
        [-1, 1].forEach((side) => {
          const pts = [];
          const maxA = i < 7 ? Math.PI * 0.94 : Math.PI * 0.70;
          for (let s = 0; s <= 14; s++) {
            const a = (s / 14) * maxA;
            pts.push(new THREE.Vector3(
              side * Math.sin(a) * rx,
              y - Math.sin(a * 0.6) * 0.12,
              -Math.cos(a) * rz - 0.04
            ));
          }
          const tube = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 16, 0.025, 7, false);
          g.add(new THREE.Mesh(tube, boneMat));
        });
      }
      const coreGlow = new THREE.Mesh(new THREE.SphereGeometry(0.42, 16, 14), wireMat);
      coreGlow.scale.set(1.2, 1.5, 0.9);
      g.add(coreGlow);
      return g;
    }

    // 2. Vertebral Column
    function buildVertebralColumn() {
      const g = new THREE.Group();
      for (let i = 0; i < 14; i++) {
        const t = i / 13;
        const y = (t - 0.5) * 2.5;
        const z = Math.sin(t * Math.PI * 1.5) * 0.16;
        const body = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.15, 0.12, 12), boneMat);
        body.position.set(0, y, z);
        g.add(body);

        const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.13, 0.035, 12), jointMat);
        disc.position.set(0, y + 0.08, z);
        g.add(disc);

        const spinous = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.08, 0.22), boneMat);
        spinous.position.set(0, y - 0.02, z - 0.16);
        g.add(spinous);

        [-1, 1].forEach((side) => {
          const tp = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.04, 0.05), boneMat);
          tp.position.set(side * 0.16, y, z - 0.04);
          g.add(tp);
        });
      }
      return g;
    }

    // 3. Stylized Anatomical Skull
    function buildSkull() {
      const g = new THREE.Group();
      const craniumGeo = new THREE.SphereGeometry(0.56, 22, 18);
      craniumGeo.scale(0.92, 1.08, 1.08);
      const cranium = new THREE.Mesh(craniumGeo, boneMat);
      cranium.position.set(0, 0.18, 0);
      g.add(cranium);
      g.add(new THREE.Mesh(craniumGeo, wireMat));

      const jaw = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.24, 0.44, 14), boneMat);
      jaw.position.set(0, -0.34, 0.18);
      jaw.rotation.x = 0.15;
      g.add(jaw);

      const orbitMat = new THREE.MeshBasicMaterial({ color: 0x020617, transparent: true, opacity: 0.82 });
      [-1, 1].forEach((side) => {
        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.14, 12, 10), orbitMat);
        eye.position.set(side * 0.21, 0.02, 0.48);
        g.add(eye);
      });
      return g;
    }

    // 4. Pelvis
    function buildPelvis() {
      const g = new THREE.Group();
      const sacrum = new THREE.Mesh(new THREE.ConeGeometry(0.24, 0.55, 8), boneMat);
      sacrum.rotation.x = Math.PI;
      sacrum.position.set(0, -0.05, -0.18);
      g.add(sacrum);

      [-1, 1].forEach((side) => {
        const wingCurve = new THREE.CatmullRomCurve3([
          new THREE.Vector3(side * 0.15, -0.25, 0.15),
          new THREE.Vector3(side * 0.65, 0.10, 0.05),
          new THREE.Vector3(side * 0.58, 0.42, -0.18),
          new THREE.Vector3(side * 0.16, 0.22, -0.22),
        ]);
        const wing = new THREE.Mesh(new THREE.TubeGeometry(wingCurve, 18, 0.11, 10, false), boneMat);
        g.add(wing);

        const archCurve = new THREE.CatmullRomCurve3([
          new THREE.Vector3(side * 0.04, -0.34, 0.22),
          new THREE.Vector3(side * 0.36, -0.38, 0.08),
          new THREE.Vector3(side * 0.46, -0.15, -0.06),
        ]);
        g.add(new THREE.Mesh(new THREE.TubeGeometry(archCurve, 12, 0.055, 8, false), boneMat));
      });
      return g;
    }

    // 5. Femur / Long Bone
    function buildFemur() {
      const g = new THREE.Group();
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.075, 1.9, 12), boneMat);
      g.add(shaft);

      const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.065, 0.36, 10), boneMat);
      neck.position.set(0.14, 1.02, 0);
      neck.rotation.z = -0.68;
      g.add(neck);

      const head = new THREE.Mesh(new THREE.SphereGeometry(0.13, 14, 12), jointMat);
      head.position.set(0.28, 1.16, 0);
      g.add(head);

      [-1, 1].forEach((side) => {
        const condyle = new THREE.Mesh(new THREE.SphereGeometry(0.11, 12, 10), jointMat);
        condyle.position.set(side * 0.08, -0.98, 0);
        g.add(condyle);
      });
      return g;
    }

    // 6. Smaller skeletal fragment
    function buildFragment() {
      const g = new THREE.Group();
      const shard = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.045, 0.45, 8), boneMat);
      g.add(shard);
      const node = new THREE.Mesh(new THREE.SphereGeometry(0.06, 8, 8), jointMat);
      node.position.y = 0.22;
      g.add(node);
      return g;
    }

    const actors = [];
    function spawn(mesh, x, y, z, scale, vx, vy, rx, ry, rz, phase) {
      mesh.position.set(x, y, z);
      mesh.scale.setScalar(scale);
      scene.add(mesh);
      actors.push({ mesh, baseX: x, baseY: y, baseZ: z, vx, vy, rx, ry, rz, phase });
    }

    // Hero & background depth-layered anatomical structures
    spawn(buildRibCage(),      3.6,  1.2, -1.5, 1.55, -0.14,  0.04, 0.08, 0.22, 0.05, 0.0);
    spawn(buildVertebralColumn(), -5.4, 0.4, -3.2, 1.25,  0.12, -0.03, 0.05, 0.18, 0.08, 1.2);
    spawn(buildSkull(),       -3.2,  3.2, -4.5, 1.35,  0.10, -0.02, 0.06, 0.26, 0.04, 2.4);
    spawn(buildPelvis(),       4.8, -2.9, -3.8, 1.35, -0.11,  0.03, 0.09, 0.20, 0.06, 3.1);
    spawn(buildFemur(),       -6.5, -2.5, -2.6, 1.15,  0.16,  0.02, 0.12, 0.15, 0.18, 4.0);
    spawn(buildFemur(),        6.8,  2.8, -5.5, 1.05, -0.13, -0.03, 0.10, 0.17, 0.14, 5.1);
    spawn(buildRibCage(),     -0.8, -3.8, -6.8, 1.15,  0.09,  0.02, 0.06, 0.14, 0.05, 1.9);

    // Floating smaller skeletal fragments across depths
    for (let i = 0; i < 14; i++) {
      const fx = (Math.random() - 0.5) * 20;
      const fy = (Math.random() - 0.5) * 11;
      const fz = -1.5 - Math.random() * 8;
      const sc = 0.45 + Math.random() * 0.55;
      const vx = (Math.random() > 0.5 ? 1 : -1) * (0.08 + Math.random() * 0.16);
      spawn(buildFragment(), fx, fy, fz, sc, vx, (Math.random() - 0.5) * 0.04, 0.22, 0.30, 0.18, i * 0.7);
    }

    // Atmospheric cyan/violet particles
    const pCount = 150;
    const pGeo = new THREE.BufferGeometry();
    const pPos = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount; i++) {
      pPos[i * 3] = (Math.random() - 0.5) * 26;
      pPos[i * 3 + 1] = (Math.random() - 0.5) * 16;
      pPos[i * 3 + 2] = -1 - Math.random() * 12;
    }
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
    const particles = new THREE.Points(
      pGeo,
      new THREE.PointsMaterial({ color: 0x60a5fa, size: 0.05, transparent: true, opacity: 0.48 })
    );
    scene.add(particles);

    let mouseX = 0, mouseY = 0;
    window.addEventListener("mousemove", (ev) => {
      mouseX = (ev.clientX / (window.innerWidth || 1)) * 2 - 1;
      mouseY = (ev.clientY / (window.innerHeight || 1)) * 2 - 1;
    }, { passive: true });

    let scrollOffset = 0;
    window.addEventListener("scroll", () => {
      scrollOffset = (window.scrollY || 0) * 0.0022;
    }, { passive: true });

    let paused = document.hidden;
    document.addEventListener("visibilitychange", () => {
      paused = document.hidden;
    });

    let lastTime = performance.now();
    let elapsed = 0;

    function renderFrame(now) {
      requestAnimationFrame(renderFrame);
      if (paused) {
        lastTime = now;
        return;
      }
      const dt = Math.min(0.05, (now - lastTime) * 0.001);
      lastTime = now;
      if (!reducedMotion) elapsed += dt;

      // Subtle camera parallax from pointer + scroll
      const targetCamX = mouseX * 0.85;
      const targetCamY = -mouseY * 0.55 - scrollOffset;
      camera.position.x += (targetCamX - camera.position.x) * 0.04;
      camera.position.y += (targetCamY - camera.position.y) * 0.04;
      camera.lookAt(0, -scrollOffset * 0.65, -2.5);

      const boundX = 12.5;
      const boundY = 7.0;
      for (let i = 0; i < actors.length; i++) {
        const a = actors[i];
        if (!reducedMotion) {
          a.mesh.position.x += a.vx * dt;
          a.mesh.position.y += a.vy * dt + Math.sin(elapsed * 0.7 + a.phase) * 0.003;
          if (a.mesh.position.x > boundX) a.mesh.position.x = -boundX;
          if (a.mesh.position.x < -boundX) a.mesh.position.x = boundX;
          if (a.mesh.position.y > boundY) a.mesh.position.y = -boundY;
          if (a.mesh.position.y < -boundY) a.mesh.position.y = boundY;

          a.mesh.rotation.x += a.rx * dt;
          a.mesh.rotation.y += a.ry * dt;
          a.mesh.rotation.z += a.rz * dt;
        }
      }

      particles.rotation.y = elapsed * 0.025;
      renderer.render(scene, camera);
    }
    requestAnimationFrame(renderFrame);

    window.addEventListener("resize", () => {
      const s = getSize();
      camera.aspect = s.w / s.h;
      camera.updateProjectionMatrix();
      renderer.setSize(s.w, s.h);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initGlobal3DAnatomy);
  } else {
    initGlobal3DAnatomy();
  }

  function initThoracicHologram() {
    const container = document.getElementById("cxr-holo-stage");
    if (!container || container.dataset.initialized === "1") return;
    if (typeof THREE === "undefined") {
      setTimeout(initThoracicHologram, 250);
      return;
    }
    container.dataset.initialized = "1";

    const width = container.clientWidth || 400;
    const height = container.clientHeight || 420;
    const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    } catch (e) {
      container.innerHTML = "<div class='holo-fallback'>3D Thoracic Hologram (WebGL unavailable)</div>";
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.setSize(width, height);
    renderer.setClearColor(0x000000, 0);
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 100);
    camera.position.set(0, 0.25, 6.1);

    // Electric blue, icy cyan, and subtle violet rim lighting
    scene.add(new THREE.AmbientLight(0x0f1d3a, 1.5));
    const keyLight = new THREE.PointLight(0x3b82f6, 3.4, 18);
    keyLight.position.set(2.8, 3.2, 3.5);
    scene.add(keyLight);

    const rimLight = new THREE.PointLight(0x22d3ee, 3.0, 18);
    rimLight.position.set(-3.2, 1.5, -2.5);
    scene.add(rimLight);

    const violetLight = new THREE.PointLight(0x8b5cf6, 2.6, 12);
    violetLight.position.set(0, -2.2, 1.4);
    scene.add(violetLight);

    const thoraxGroup = new THREE.Group();
    thoraxGroup.position.y = 3.8;
    scene.add(thoraxGroup);

    const boneMat = new THREE.MeshPhysicalMaterial({
      color: 0xcbe4ff,
      emissive: 0x1e3a8a,
      emissiveIntensity: 0.45,
      roughness: 0.28,
      metalness: 0.16,
      transparent: true,
      opacity: 0.80,
    });

    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.18,
    });

    const lungMat = new THREE.MeshPhysicalMaterial({
      color: 0x22d3ee,
      emissive: 0x2563eb,
      emissiveIntensity: 0.72,
      roughness: 0.18,
      metalness: 0.08,
      transparent: true,
      opacity: 0.30,
      side: THREE.DoubleSide,
    });

    // Thoracic spine (12 vertebrae)
    const spineGroup = new THREE.Group();
    for (let i = 0; i < 12; i++) {
      const y = 1.05 - i * 0.19;
      const vMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.12, 0.13, 12), boneMat);
      vMesh.position.set(0, y, -0.58 - Math.sin((i / 11) * Math.PI) * 0.12);
      spineGroup.add(vMesh);

      const spinous = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.07, 0.16), boneMat);
      spinous.position.set(0, y - 0.02, vMesh.position.z - 0.12);
      spineGroup.add(spinous);
    }
    thoraxGroup.add(spineGroup);

    // Sternum
    const sternum = new THREE.Mesh(new THREE.BoxGeometry(0.16, 1.05, 0.07), boneMat);
    sternum.position.set(0, 0.18, 0.56);
    sternum.rotation.x = -0.1;
    thoraxGroup.add(sternum);

    // 10 pairs of curved ribs
    for (let i = 0; i < 10; i++) {
      const t = i / 9;
      const y = 0.95 - t * 1.75;
      const rx = 0.52 + Math.sin(t * Math.PI * 0.85) * 0.52;
      const rz = 0.44 + Math.sin(t * Math.PI * 0.85) * 0.24;
      const radius = 0.028 - t * 0.004;

      [-1, 1].forEach((side) => {
        const pts = [];
        const segs = 18;
        const maxAngle = i < 7 ? Math.PI * 0.94 : Math.PI * 0.72;
        for (let s = 0; s <= segs; s++) {
          const a = (s / segs) * maxAngle;
          pts.push(new THREE.Vector3(
            side * Math.sin(a) * rx,
            y - Math.sin(a * 0.6) * (0.14 + t * 0.08),
            -Math.cos(a) * rz - 0.06
          ));
        }
        thoraxGroup.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 20, radius, 8, false), boneMat));
      });
    }

    // Clavicles
    [-1, 1].forEach((side) => {
      const cCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(side * 0.08, 0.82, 0.52),
        new THREE.Vector3(side * 0.45, 0.94, 0.35),
        new THREE.Vector3(side * 0.95, 0.9, -0.05),
      ]);
      thoraxGroup.add(new THREE.Mesh(new THREE.TubeGeometry(cCurve, 16, 0.032, 8, false), boneMat));
    });

    // Translucent glowing lungs + wireframe overlay
    [-1, 1].forEach((side) => {
      const lungGeo = new THREE.SphereGeometry(0.46, 24, 20);
      lungGeo.scale(0.86, 1.75, 0.92);
      const lung = new THREE.Mesh(lungGeo, lungMat);
      lung.position.set(side * 0.44, 0.14, -0.02);
      lung.rotation.z = side * -0.1;
      thoraxGroup.add(lung);

      const lungWire = new THREE.Mesh(lungGeo, wireMat);
      lungWire.position.copy(lung.position);
      lungWire.rotation.copy(lung.rotation);
      thoraxGroup.add(lungWire);
    });

    // Trachea
    const trachea = new THREE.Mesh(
      new THREE.CylinderGeometry(0.055, 0.055, 0.72, 12),
      new THREE.MeshBasicMaterial({ color: 0x67e8f9, transparent: true, opacity: 0.70 })
    );
    trachea.position.set(0, 0.86, 0.02);
    thoraxGroup.add(trachea);

    // Circular holographic scanning platform beneath
    const platformGroup = new THREE.Group();
    platformGroup.position.y = -1.65;
    scene.add(platformGroup);

    const ring1 = new THREE.Mesh(
      new THREE.RingGeometry(1.15, 1.22, 64),
      new THREE.MeshBasicMaterial({ color: 0x3b82f6, side: THREE.DoubleSide, transparent: true, opacity: 0.75 })
    );
    ring1.rotation.x = -Math.PI / 2;
    platformGroup.add(ring1);

    const ring2 = new THREE.Mesh(
      new THREE.RingGeometry(1.48, 1.52, 64),
      new THREE.MeshBasicMaterial({ color: 0x8b5cf6, side: THREE.DoubleSide, transparent: true, opacity: 0.48 })
    );
    ring2.rotation.x = -Math.PI / 2;
    platformGroup.add(ring2);

    const disc = new THREE.Mesh(
      new THREE.CircleGeometry(1.15, 48),
      new THREE.MeshBasicMaterial({ color: 0x1e3a8a, side: THREE.DoubleSide, transparent: true, opacity: 0.18 })
    );
    disc.rotation.x = -Math.PI / 2;
    platformGroup.add(disc);

    // Animated vertical scan ring
    const scanRing = new THREE.Mesh(
      new THREE.TorusGeometry(1.18, 0.015, 8, 64),
      new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.70 })
    );
    scanRing.rotation.x = Math.PI / 2;
    scene.add(scanRing);

    // Ambient floating particles
    const pCount = 75;
    const pGeo = new THREE.BufferGeometry();
    const pPos = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount; i++) {
      pPos[i * 3] = (Math.random() - 0.5) * 6.5;
      pPos[i * 3 + 1] = (Math.random() - 0.5) * 5.0;
      pPos[i * 3 + 2] = (Math.random() - 0.5) * 4.5;
    }
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
    const particles = new THREE.Points(
      pGeo,
      new THREE.PointsMaterial({ color: 0x67e8f9, size: 0.032, transparent: true, opacity: 0.55 })
    );
    scene.add(particles);

    let targetRotX = 0;
    let mouseOffsetY = 0;
    container.addEventListener("mousemove", (ev) => {
      const rect = container.getBoundingClientRect();
      const nx = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = ((ev.clientY - rect.top) / rect.height) * 2 - 1;
      mouseOffsetY = nx * 0.25;
      targetRotX = ny * 0.12;
    }, { passive: true });

    const startTime = performance.now();
    function animate(now) {
      requestAnimationFrame(animate);
      if (document.hidden) return;
      const t = reducedMotion ? 2.0 : (now - startTime) * 0.001;

      const progress = Math.min(1, t / 1.8);
      const eased = 1 - Math.pow(1 - progress, 3);
      const baseY = 3.8 * (1 - eased) + 0.08 * eased;
      thoraxGroup.position.y = baseY + (reducedMotion ? 0 : Math.sin(t * 1.4) * 0.07);

      thoraxGroup.rotation.y = (reducedMotion ? 0.35 : t * 0.35) + mouseOffsetY;
      thoraxGroup.rotation.x += (targetRotX - thoraxGroup.rotation.x) * 0.05;

      const scanPhase = (t * 0.45) % 1;
      scanRing.position.y = -1.45 + scanPhase * 2.75;
      scanRing.material.opacity = Math.sin(scanPhase * Math.PI) * 0.72;

      ring1.rotation.z = t * 0.25;
      ring2.rotation.z = -t * 0.18;
      particles.rotation.y = t * 0.04;

      renderer.render(scene, camera);
    }
    requestAnimationFrame(animate);

    window.addEventListener("resize", () => {
      const w = container.clientWidth || 400;
      const h = container.clientHeight || 420;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => setTimeout(initThoracicHologram, 150));
  } else {
    setTimeout(initThoracicHologram, 150);
  }
  const holoObs = new MutationObserver(() => initThoracicHologram());
  holoObs.observe(document.documentElement, { childList: true, subtree: true });
})();
</script>
"""

CUSTOM_CSS = """
:root {
  --bg-black: #02040a;
  --bg-navy: #060d1f;
  --bg-charcoal: #0a101d;
  --glass-bg: rgba(8, 15, 32, 0.72);
  --glass-bg-strong: rgba(6, 12, 26, 0.84);
  --border-blue: rgba(59, 130, 246, 0.28);
  --border-cyan: rgba(34, 211, 238, 0.24);
  --border-subtle: rgba(148, 163, 184, 0.14);
  --electric-blue: #3b82f6;
  --icy-cyan: #22d3ee;
  --violet: #8b5cf6;
  --text-white: #f8fafc;
  --text-cool: #94a3b8;
}

/* Full-website persistent 3D background */
#cxr-global-3d-bg {
  position: fixed !important;
  inset: 0 !important;
  width: 100vw !important;
  height: 100vh !important;
  z-index: 0 !important;
  pointer-events: none !important;
  overflow: hidden !important;
  background: radial-gradient(circle at 20% 15%, #0b1836 0%, #040814 55%, #02040a 100%);
}
#cxr-global-3d-bg canvas {
  width: 100% !important;
  height: 100% !important;
  display: block !important;
  filter: blur(0.4px) saturate(1.1);
}
#cxr-bg-scrim {
  position: fixed !important;
  inset: 0 !important;
  z-index: 1 !important;
  pointer-events: none !important;
  background: radial-gradient(circle at 50% 25%, rgba(4, 9, 22, 0.28), rgba(2, 4, 10, 0.62) 85%);
}

html, body {
  background: #02040a !important;
  color: var(--text-white) !important;
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
  scroll-behavior: smooth;
  overflow-x: hidden !important;
}

.gradio-container {
  position: relative !important;
  z-index: 2 !important;
  background: transparent !important;
  max-width: 1380px !important;
  margin: 0 auto !important;
  padding: 18px 24px 56px !important;
  color: var(--text-white) !important;
}

/* Glassmorphism panels */
.cxr-glass {
  background: var(--glass-bg) !important;
  backdrop-filter: blur(18px) !important;
  -webkit-backdrop-filter: blur(18px) !important;
  border: 1px solid var(--border-blue) !important;
  border-radius: 16px !important;
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(148, 163, 184, 0.12) !important;
  padding: 20px !important;
  transition: border-color 0.25s ease, box-shadow 0.25s ease !important;
}
.cxr-glass:hover {
  border-color: rgba(34, 211, 238, 0.40) !important;
}

/* Entrance fade */
@keyframes fadeSlideUp {
  from { opacity: 0; transform: translateY(14px); }
  to { opacity: 1; transform: translateY(0); }
}
.cxr-hero-row, .cxr-glass, .cxr-nav {
  animation: fadeSlideUp 0.55s ease-out both;
}

/* Top Navbar */
.cxr-nav {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
  padding: 12px 22px;
  margin-bottom: 22px;
  background: rgba(7, 13, 28, 0.78);
  backdrop-filter: blur(16px);
  border: 1px solid var(--border-blue);
  border-radius: 14px;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
}
.cxr-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-family: 'Space Grotesk', sans-serif;
  font-weight: 700;
  font-size: 1.08rem;
  letter-spacing: 0.02em;
  color: #f8fafc;
}
.cxr-brand-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--icy-cyan);
  box-shadow: 0 0 14px var(--icy-cyan), 0 0 24px var(--electric-blue);
}
.cxr-nav-links {
  display: flex;
  gap: 20px;
  font-size: 0.86rem;
}
.cxr-nav-links a {
  color: var(--text-cool);
  text-decoration: none;
  transition: color 0.2s ease;
}
.cxr-nav-links a:hover { color: var(--icy-cyan); }
.cxr-pill-badge {
  font-size: 0.75rem;
  font-weight: 600;
  padding: 5px 12px;
  border-radius: 999px;
  background: rgba(59, 130, 246, 0.14);
  border: 1px solid rgba(59, 130, 246, 0.38);
  color: #93c5fd;
  white-space: nowrap;
}

/* Hero Section */
.cxr-hero-row {
  align-items: center !important;
  gap: 24px !important;
  margin-bottom: 30px !important;
}
.cxr-hero-left {
  padding: 10px 4px;
}
.cxr-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 0.75rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.11em;
  color: #67e8f9;
  background: rgba(34, 211, 238, 0.10);
  border: 1px solid rgba(34, 211, 238, 0.30);
  padding: 6px 14px;
  border-radius: 999px;
  margin-bottom: 16px;
}
.cxr-hero-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: clamp(2.15rem, 3.6vw, 3.25rem);
  font-weight: 700;
  line-height: 1.07;
  letter-spacing: -0.025em;
  color: #f8fafc;
  margin: 0 0 16px 0;
}
.cxr-accent-text {
  background: linear-gradient(120deg, #60a5fa 0%, #22d3ee 50%, #a78bfa 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.cxr-hero-desc {
  font-size: 0.98rem;
  line-height: 1.62;
  color: #cbd5e1;
  margin-bottom: 24px;
  max-width: 560px;
}
.cxr-cta-group {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 24px;
}
.cxr-btn-primary {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 12px 24px;
  border-radius: 10px;
  background: linear-gradient(135deg, #3b82f6 0%, #22d3ee 100%);
  color: #020617 !important;
  font-weight: 700;
  font-size: 0.92rem;
  text-decoration: none;
  box-shadow: 0 8px 26px rgba(59, 130, 246, 0.38);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.cxr-btn-primary:hover {
  transform: translateY(-2px);
  box-shadow: 0 12px 32px rgba(34, 211, 238, 0.50);
}
.cxr-btn-secondary {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 12px 22px;
  border-radius: 10px;
  background: rgba(139, 92, 246, 0.10);
  border: 1px solid rgba(139, 92, 246, 0.38);
  color: #e2e8f0 !important;
  font-weight: 600;
  font-size: 0.92rem;
  text-decoration: none;
  transition: border-color 0.2s ease, background 0.2s ease, transform 0.2s ease;
}
.cxr-btn-secondary:hover {
  border-color: rgba(34, 211, 238, 0.55);
  background: rgba(59, 130, 246, 0.16);
  transform: translateY(-1px);
}

.cxr-feature-pills {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
}
.cxr-feature-pill {
  background: rgba(8, 16, 34, 0.72);
  backdrop-filter: blur(12px);
  border: 1px solid var(--border-subtle);
  border-radius: 12px;
  padding: 12px 14px;
  transition: border-color 0.25s ease, transform 0.25s ease, box-shadow 0.25s ease;
}
.cxr-feature-pill:hover {
  border-color: rgba(59, 130, 246, 0.55);
  box-shadow: 0 8px 24px rgba(34, 211, 238, 0.14);
  transform: translateY(-2px);
}
.cxr-feature-pill-title {
  font-size: 0.80rem;
  font-weight: 600;
  color: #f8fafc;
  margin-bottom: 3px;
}
.cxr-feature-pill-sub {
  font-size: 0.72rem;
  color: var(--text-cool);
}

/* Right Floating Analysis Console */
.cxr-hero-card {
  background: var(--glass-bg-strong);
  backdrop-filter: blur(20px);
  border: 1px solid rgba(59, 130, 246, 0.32);
  border-radius: 16px;
  padding: 20px;
  box-shadow: 0 22px 50px rgba(0, 0, 0, 0.65), 0 0 32px rgba(59, 130, 246, 0.10);
}
.cxr-hero-card-hdr {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 14px;
  font-size: 0.78rem;
  font-weight: 600;
  color: #93c5fd;
  text-transform: uppercase;
  letter-spacing: 0.07em;
}
.cxr-live-dot {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: #67e8f9;
}
.cxr-live-dot::before {
  content: "";
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #22d3ee;
  box-shadow: 0 0 10px #22d3ee;
  animation: pulseCyan 1.8s infinite ease-in-out;
}
@keyframes pulseCyan {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.45; transform: scale(1.25); }
}

/* Score bars */
.cxr-score-row { margin-bottom: 11px; }
.cxr-score-meta {
  display: flex;
  justify-content: space-between;
  font-size: 0.83rem;
  margin-bottom: 4px;
  color: #e2e8f0;
}
.cxr-score-pct {
  font-family: 'JetBrains Mono', monospace;
  font-weight: 600;
  color: #67e8f9;
}
.cxr-score-track {
  width: 100%;
  height: 7px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.14);
  overflow: hidden;
}
.cxr-score-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #3b82f6 0%, #22d3ee 60%, #8b5cf6 100%);
  transition: width 0.5s ease;
}

/* Workspace Section */
.cxr-section-hdr {
  margin: 22px 0 14px;
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
}
.cxr-section-hdr h2 {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.5rem;
  font-weight: 700;
  color: #f8fafc;
  margin: 0;
}
.cxr-section-hdr span {
  font-size: 0.85rem;
  color: var(--text-cool);
}

/* Futuristic scanner frame around X-ray upload */
.cxr-scanner-box {
  position: relative;
  border: 1px dashed rgba(34, 211, 238, 0.42) !important;
  border-radius: 14px !important;
  background: rgba(4, 10, 24, 0.72) !important;
  box-shadow: inset 0 0 24px rgba(59, 130, 246, 0.10) !important;
}

/* Readable report card */
.cxr-report-card {
  background: rgba(6, 13, 28, 0.82);
  border: 1px solid var(--border-cyan);
  border-radius: 14px;
  padding: 16px 18px;
  line-height: 1.65;
  font-size: 0.94rem;
  color: #e2e8f0;
}
.cxr-report-label {
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #60a5fa;
  margin-bottom: 8px;
}

/* Gradio Component Overrides */
.gradio-container .gr-box,
.gradio-container .block,
.gradio-container .form {
  background: rgba(7, 14, 30, 0.64) !important;
  border-color: rgba(59, 130, 246, 0.22) !important;
  border-radius: 14px !important;
}
.gradio-container label,
.gradio-container .label-wrap span {
  color: #cbd5e1 !important;
}
.gradio-container button.primary {
  background: linear-gradient(135deg, #3b82f6 0%, #22d3ee 100%) !important;
  color: #020617 !important;
  font-weight: 700 !important;
  border: none !important;
  border-radius: 10px !important;
  box-shadow: 0 8px 24px rgba(59, 130, 246, 0.35) !important;
  transition: transform 0.18s ease, box-shadow 0.18s ease !important;
}
.gradio-container button.primary:hover {
  transform: translateY(-1px) !important;
  box-shadow: 0 12px 30px rgba(34, 211, 238, 0.48) !important;
}
.gradio-container button.secondary {
  background: rgba(139, 92, 246, 0.10) !important;
  border: 1px solid rgba(139, 92, 246, 0.32) !important;
  color: #e2e8f0 !important;
  border-radius: 10px !important;
}
.gradio-container button.secondary:hover {
  border-color: rgba(34, 211, 238, 0.50) !important;
  background: rgba(59, 130, 246, 0.16) !important;
}
.gradio-container input[type="range"] {
  accent-color: #3b82f6 !important;
}
.gradio-container .radio-group {
  gap: 6px !important;
}

/* Radiology AI Companion Workstation */
.cxr-companion-shell {
  margin-top: 26px !important;
  border-color: rgba(139, 92, 246, 0.30) !important;
}
.cxr-companion-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 10px;
}
.cxr-companion-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.32rem;
  font-weight: 700;
  color: #f8fafc;
  margin: 0;
}
.cxr-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 0.75rem;
  font-weight: 600;
  padding: 5px 12px;
  border-radius: 999px;
}
.cxr-status-online {
  background: rgba(59, 130, 246, 0.16);
  border: 1px solid rgba(34, 211, 238, 0.42);
  color: #67e8f9;
}
.cxr-status-offline {
  background: rgba(139, 92, 246, 0.14);
  border: 1px solid rgba(167, 139, 250, 0.40);
  color: #c4b5fd;
}
.cxr-disclaimer-bar {
  font-size: 0.79rem;
  line-height: 1.45;
  color: #cbd5e1;
  background: rgba(4, 10, 24, 0.76);
  border: 1px solid rgba(59, 130, 246, 0.24);
  border-left: 3px solid #8b5cf6;
  border-radius: 10px;
  padding: 10px 14px;
  margin-bottom: 14px;
}
.cxr-chatbot-box .message-wrap,
.cxr-chatbot-box .wrapper {
  background: rgba(4, 9, 20, 0.70) !important;
}
.cxr-chatbot-box .message.user {
  background: linear-gradient(135deg, rgba(59, 130, 246, 0.24), rgba(34, 211, 238, 0.16)) !important;
  border: 1px solid rgba(59, 130, 246, 0.40) !important;
  border-radius: 14px !important;
  color: #f8fafc !important;
}
.cxr-chatbot-box .message.bot {
  background: rgba(9, 16, 34, 0.88) !important;
  border: 1px solid rgba(139, 92, 246, 0.22) !important;
  border-radius: 14px !important;
  color: #e2e8f0 !important;
}
.cxr-quick-row {
  gap: 8px !important;
  margin: 10px 0 !important;
}
.cxr-quick-btn button {
  background: rgba(59, 130, 246, 0.10) !important;
  border: 1px solid rgba(59, 130, 246, 0.34) !important;
  color: #93c5fd !important;
  font-size: 0.80rem !important;
  font-weight: 500 !important;
  border-radius: 999px !important;
  padding: 6px 12px !important;
  transition: background 0.2s ease, border-color 0.2s ease, transform 0.15s ease !important;
}
.cxr-quick-btn button:hover {
  background: rgba(34, 211, 238, 0.18) !important;
  border-color: rgba(34, 211, 238, 0.58) !important;
  color: #f8fafc !important;
  transform: translateY(-1px) !important;
}

/* Hero 3D Lungs Hologram */
#cxr-holo-wrap {
  position: relative;
  height: 430px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 20px;
  background: radial-gradient(circle at 50% 52%, rgba(59, 130, 246, 0.14), rgba(6, 13, 28, 0.35) 68%, transparent);
  border: 1px solid rgba(59, 130, 246, 0.22);
  backdrop-filter: blur(8px);
  overflow: hidden;
}
#cxr-holo-stage {
  width: 100%;
  height: 100%;
  cursor: grab;
}
.holo-scan-overlay {
  position: absolute;
  bottom: 14px;
  left: 50%;
  transform: translateX(-50%);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.70rem;
  letter-spacing: 0.08em;
  color: #67e8f9;
  background: rgba(4, 10, 24, 0.80);
  border: 1px solid rgba(59, 130, 246, 0.36);
  padding: 4px 12px;
  border-radius: 999px;
  pointer-events: none;
  white-space: nowrap;
}

@media (max-width: 960px) {
  .cxr-feature-pills {
    grid-template-columns: 1fr;
  }
  #cxr-holo-wrap {
    height: 320px;
  }
}
@media (max-width: 768px) {
  .gradio-container {
    padding: 12px 14px 40px !important;
    max-width: 100% !important;
    overflow-x: hidden !important;
  }
  .gradio-container .gr-row > div,
  .cxr-hero-row > div {
    min-width: 0 !important;
  }
  .cxr-quick-row {
    flex-direction: column !important;
  }
}
"""
