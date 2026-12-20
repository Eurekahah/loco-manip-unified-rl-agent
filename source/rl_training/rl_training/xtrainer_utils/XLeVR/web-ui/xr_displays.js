/* Shared atlas video with independently tracked displays. */
AFRAME.registerComponent('robot-displays', {
  init() {
    this.config = this.el.robotDisplayConfig;
    this.layout = this.config.layout;
    this.video = document.createElement('video');
    this.video.muted = true;
    this.video.playsInline = true;
    this.texture = new THREE.VideoTexture(this.video);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.generateMipmaps = false;
    this.texture.minFilter = THREE.LinearFilter;
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.layout.width;
    this.canvas.height = this.layout.height;
    this.canvasTexture = new THREE.CanvasTexture(this.canvas);
    this.canvasTexture.colorSpace = THREE.SRGBColorSpace;
    this.canvasTexture.generateMipmaps = false;
    this.canvasTexture.minFilter = THREE.LinearFilter;
    this.lastFrame = -Infinity;
    this.video.requestVideoFrameCallback(this.onFrame = () => {
      this.lastFrame = performance.now();
      this.video.requestVideoFrameCallback(this.onFrame);
    });
    this.group = new THREE.Group();
    this.el.object3D.add(this.group);
    const material = new THREE.MeshBasicMaterial({map: this.texture, side: THREE.DoubleSide, toneMapped: false});
    const sphere = new THREE.SphereGeometry(15, 64, 40);
    sphere.rotateY(Math.PI / 2);
    const uv = sphere.attributes.uv;
    const [px, py, pw, ph] = this.layout.regions.panorama;
    for (let i = 0; i < uv.count; i++) {
      const u = this.config.mirror ? 1 - uv.getX(i) : uv.getX(i);
      uv.setXY(i, (px + 0.5 + u * (pw - 1)) / this.layout.width,
        1 - (py + ph - 0.5 - uv.getY(i) * (ph - 1)) / this.layout.height);
    }
    this.sphere = new THREE.Mesh(sphere, material);
    this.sphere.material = material.clone();
    this.sphere.material.side = THREE.BackSide;
    this.group.add(this.sphere);
    this.left = this.panel(0.24, 0.18, this.layout.regions.front, material);
    this.right = this.panel(0.20, 0.20, this.layout.regions.wrist, material);
    if (this.config.overview) {
      this.overview = this.panel(0.52, 0.52 * 9 / 16, this.layout.regions.overview, material);
      this.overviewEnabled = true;
      this.overviewStickPressed = false;
    }
    this.black = new THREE.MeshBasicMaterial({color: 0, side: THREE.BackSide});
    this.liveMaterial = this.sphere.material;
    this.status = document.createElement('a-text');
    this.status.setAttribute('font', 'vendor/Roboto-msdf.json');
    this.status.setAttribute('font-image', 'vendor/Roboto-msdf.png');
    this.status.setAttribute('value', 'Waiting for live video');
    this.status.setAttribute('align', 'center');
    this.status.setAttribute('position', '0 0 -1');
    this.status.setAttribute('scale', '0.25 0.25 0.25');
    document.querySelector('#headset').appendChild(this.status);
    this.group.visible = false;
    this.status.setAttribute('visible', false);
    this.generation = 0;
    this.focus = 0;
    this.heldSince = null;
    this.focusUntil = -Infinity;
    this.calibrated = false;
    this.enter = () => {
      if (this.el.is('ar-mode')) return;
      this.group.visible = true; this.calibrated = false; this.connect();
    };
    this.exit = () => { this.group.visible = false; this.status.setAttribute('visible', false); this.disconnect(); };
    this.el.addEventListener('enter-vr', this.enter);
    this.el.addEventListener('exit-vr', this.exit);
  },
  panel(w, h, [x, y, width, height], material) {
    const geometry = new THREE.PlaneGeometry(w, h);
    const uv = geometry.attributes.uv;
    for (let i = 0; i < uv.count; i++) {
      uv.setXY(i, (x + 0.5 + uv.getX(i) * (width - 1)) / this.layout.width,
        1 - (y + height - 0.5 - uv.getY(i) * (height - 1)) / this.layout.height);
    }
    const mesh = new THREE.Mesh(geometry, material);
    this.group.add(mesh);
    return mesh;
  },
  async connect() {
    this.disconnect();
    const generation = this.generation;
    if (this.config.transport === 'webcodecs' || this.useWebCodecs) {
      this.startWebCodecs(generation);
      return;
    }
    try {
      const configResponse = await fetch('/vr-media/config');
      if (!configResponse.ok) throw Error('Media service unavailable');
      const config = await configResponse.json();
      if (generation !== this.generation) return;
      if (this.config.transport === 'auto' && !config.iceServers.length) {
        this.useWebCodecs = true;
        this.connect();
        return;
      }
      this.liveMaterial.map = this.texture;
      this.left.material.map = this.texture;
      const pc = this.pc = new RTCPeerConnection({iceServers: config.iceServers, iceTransportPolicy: 'relay'});
      const transceiver = pc.addTransceiver('video', {direction: 'recvonly'});
      transceiver.setCodecPreferences(RTCRtpReceiver.getCapabilities('video').codecs.filter(c => c.mimeType.toLowerCase() === 'video/h264'));
      pc.ontrack = event => {
        this.video.srcObject = new MediaStream([event.track]);
        this.video.play().catch(console.error);
      };
      pc.onconnectionstatechange = () => {
        if (this.config.transport === 'auto' && pc.connectionState === 'failed') {
          this.useWebCodecs = true;
          this.connect();
          return;
        }
        if (pc.connectionState === 'failed' || pc.connectionState === 'disconnected') this.retry(generation);
      };
      await pc.setLocalDescription(await pc.createOffer());
      await new Promise(resolve => {
        const check = () => { if (pc.iceGatheringState === 'complete') resolve(); };
        pc.addEventListener('icegatheringstatechange', check);
        check();
        setTimeout(resolve, 10000);
      });
      if (generation !== this.generation) return;
      if (this.config.transport === 'auto' && !pc.localDescription.sdp.includes('a=candidate:')) {
        this.useWebCodecs = true;
        this.connect();
        return;
      }
      const response = await fetch('/vr-media/offer', {method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(pc.localDescription)});
      if (!response.ok) throw Error('Media offer failed');
      await pc.setRemoteDescription(await response.json());
    } catch (error) {
      console.warn(error);
      this.retry(generation);
    }
  },
  startWebCodecs(generation) {
    try {
      this.receiver = new H264Receiver(
        `wss://${location.hostname}:${this.config.controlPort}/h264`, this.canvas,
        () => { this.lastFrame = performance.now(); this.canvasTexture.needsUpdate = true; },
        () => this.retry(generation), this.layout
      );
      this.liveMaterial.map = this.canvasTexture;
      this.left.material.map = this.canvasTexture;
      this.right.material.map = this.canvasTexture;
    } catch (error) { console.error(error); this.retry(generation); }
  },
  retry(generation) {
    clearTimeout(this.retryTimer);
    this.retryTimer = setTimeout(() => {
      if (generation === this.generation && this.group.visible) this.connect();
    }, 2000);
  },
  disconnect() {
    this.generation++;
    clearTimeout(this.retryTimer);
    this.receiver?.close();
    this.receiver = null;
    this.pc?.close();
    this.pc = null;
    this.video.srcObject = null;
    this.lastFrame = -Infinity;
    this.focus = 0;
    this.heldSince = null;
    this.focusUntil = -Infinity;
  },
  focusTarget(grip, time, available) {
    if (!available) {
      this.heldSince = null;
      this.focusUntil = -Infinity;
      return 0;
    }
    if (grip) {
      if (this.heldSince === null) this.heldSince = time;
      if (time - this.heldSince >= 120 || time < this.focusUntil) this.focusUntil = time + 1000;
    } else if (this.heldSince !== null) {
      // Count the full second from release, not the last rendered held frame.
      if (time < this.focusUntil) this.focusUntil = time + 1000;
      this.heldSince = null;
    }
    return time < this.focusUntil ? 1 : 0;
  },
  tick(time, delta) {
    if (!this.group.visible) return;
    const xr = this.el.renderer.xr;
    const session = xr.getSession(), frame = this.el.frame, space = xr.getReferenceSpace();
    const pose = frame && space && frame.getViewerPose(space);
    if (!session || !pose) return;
    const p = pose.transform.position, q = pose.transform.orientation;
    const head = new THREE.Vector3(p.x,p.y,p.z);
    const headRotation = new THREE.Quaternion(q.x,q.y,q.z,q.w);
    const forward = new THREE.Vector3(0,0,-1).applyQuaternion(headRotation);
    this.sphere.position.copy(head);
    if (!this.calibrated) {
      this.sphere.rotation.y = Math.atan2(-forward.x,-forward.z);
      this.calibrated = true;
    }
    const live = performance.now() - this.lastFrame < 750;
    this.sphere.material = live ? this.liveMaterial : this.black;
    this.status.setAttribute('visible', !live);
    let rightSource;
    for (const [hand, panel] of [['left', this.left], ['right', this.right]]) {
      const source = Array.from(session.inputSources).find(s => s.handedness === hand && s.gripSpace);
      const handPose = source && frame.getPose(source.gripSpace, space);
      panel.visible = !!handPose && live;
      if (!handPose) continue;
      const hp = handPose.transform.position;
      panel.position.set(hp.x, hp.y + 0.18, hp.z);
      panel.lookAt(head.x, panel.position.y, head.z);
      if (hand === 'right') rightSource = source;
    }
    if (this.overview) {
      const pressed = !!rightSource?.gamepad?.buttons[3]?.pressed;
      if (pressed && !this.overviewStickPressed && session.visibilityState === 'visible') {
        this.overviewEnabled = !this.overviewEnabled;
      }
      this.overviewStickPressed = pressed;
      this.overview.visible = live && this.overviewEnabled;
      this.overview.position.copy(new THREE.Vector3(0.35, 0.34, -1.15).applyQuaternion(headRotation).add(head));
      this.overview.lookAt(head);
    }
    const control = this.el.components['controller-updater'];
    const grip = live && session.visibilityState === 'visible' && rightSource && control?.websocket?.readyState === WebSocket.OPEN && (this.config.focus || this.config.manipulation) && rightSource.gamepad?.buttons[1]?.pressed;
    const target = this.focusTarget(grip, time, live && session.visibilityState === 'visible');
    this.focus = THREE.MathUtils.lerp(this.focus, target, Math.min(1, delta / 150));
    if (this.right.visible) {
      const near = head.clone().addScaledVector(forward, 0.8);
      near.y -= 0.12;
      if (this.config.manipulation && this.overview) {
        near.copy(new THREE.Vector3(-0.23, -0.10, -0.85).applyQuaternion(headRotation).add(head));
        if (target || this.focus > 0.01) this.overview.visible = live;
        const side = new THREE.Vector3(0.28, -0.10, -0.85).applyQuaternion(headRotation).add(head);
        this.overview.position.lerp(side, this.focus);
        this.overview.lookAt(head);
      }
      this.right.position.lerp(near, this.focus);
      this.right.lookAt(head.x, this.right.position.y, head.z);
      this.right.scale.setScalar(1 + 1.25 * this.focus);
    }
  }
});

document.addEventListener('DOMContentLoaded', async () => {
  try {
    const response = await fetch('/vr-display-config');
    if (!response.ok) return;
    const config = await response.json();
    if (!config.enabled) return;
    const scene = document.querySelector('a-scene');
    scene.robotDisplayConfig = config;
    for (const id of ['leftHand','rightHand']) document.getElementById(id).setAttribute('oculus-touch-controls','model',false);
    scene.setAttribute('robot-displays', '');
    for (const id of ['headsetInfo','leftHandInfo','rightHandInfo']) document.getElementById(id).setAttribute('visible', false);
    const button = document.createElement('button');
    button.textContent = 'Enter immersive robot view';
    Object.assign(button.style, {position:'fixed', top:'20%', left:'50%', transform:'translateX(-50%)', zIndex:10000, padding:'18px'});
    button.onclick = async () => { try { await scene.enterVR(false); } catch (e) { button.textContent = String(e); } };
    scene.addEventListener('enter-vr', () => button.style.display = 'none');
    scene.addEventListener('exit-vr', () => button.style.display = 'block');
    document.body.appendChild(button);
  } catch (error) { console.warn('VR display configuration', error); }
});
