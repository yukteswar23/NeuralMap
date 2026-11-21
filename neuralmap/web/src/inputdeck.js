// Floating input-injection deck for the standalone Signal Laboratory. It turns the saved probe into a
// calibrated texture above layer 0, then animates a scan line and carrier stream into the first layer.

import * as THREE from 'three';
import { textSprite } from './scene.js';
import { tokens } from './theme.js';
import { probeTileRect } from './simulation.js';

function line(points, material) {
  return new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points), material);
}

export class InputDeck {
  constructor(scene3d, layout, client) {
    this.scene3d = scene3d;
    this.layout = layout;
    this.client = client;
    this.root = new THREE.Group();
    this.root.name = 'input-injection-deck';
    (scene3d.fx ?? scene3d.scene).add(this.root);
    this.time = 0;
    this.burst = 0;
    this.sample = 0;
    this._sampleClock = 0;
    const first = layout.get(layout.order[0]);
    this.size = Math.max(4.5, Math.min(7.5, first.w * 0.78));
    this.deckY = first.y + 4.4;
    this.targetY = first.y + Math.max(0.35, first.h * 0.55);
    this.textureCanvas = document.createElement('canvas');
    this.textureCanvas.width = this.textureCanvas.height = 256;
    this.texture = new THREE.CanvasTexture(this.textureCanvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.magFilter = THREE.NearestFilter;
    this.texture.minFilter = THREE.LinearFilter;
    this._drawFallback('ACQUIRING PROBE');
    this._build();
    this.ready = this._loadProbe();
  }

  _build() {
    const T = tokens(), s = this.size, y = this.deckY;
    const plate = new THREE.Mesh(new THREE.PlaneGeometry(s, s), new THREE.MeshBasicMaterial({ map: this.texture, side: THREE.DoubleSide }));
    plate.rotation.x = -Math.PI / 2; plate.position.y = y; plate.renderOrder = 4;
    this.root.add(plate);

    const frameMat = new THREE.LineBasicMaterial({ color: T.accent, transparent: true, opacity: 0.9, depthWrite: false });
    const h = s / 2, k = s * 0.14;
    const fp = [];
    for (const [x, z, sx, sz] of [[-h,-h,1,1],[h,-h,-1,1],[h,h,-1,-1],[-h,h,1,-1]]) {
      fp.push(new THREE.Vector3(x,y+.03,z),new THREE.Vector3(x+sx*k,y+.03,z),new THREE.Vector3(x,y+.03,z),new THREE.Vector3(x,y+.03,z+sz*k));
    }
    this.root.add(line(fp, frameMat));

    const railMat = new THREE.LineBasicMaterial({ color: T.ink2, transparent: true, opacity: 0.45, depthWrite: false });
    const rails = [];
    for (let i = -2; i <= 2; i++) {
      const p = i * s / 5;
      rails.push(new THREE.Vector3(-h,y+.02,p),new THREE.Vector3(h,y+.02,p));
      rails.push(new THREE.Vector3(p,y+.02,-h),new THREE.Vector3(p,y+.02,h));
    }
    this.root.add(line(rails, railMat));

    const scanGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-h,y+.08,0),new THREE.Vector3(h,y+.08,0)]);
    this.scan = new THREE.Line(scanGeo, new THREE.LineBasicMaterial({ color: T.pulseBwd, transparent: true, opacity: 0.95, depthTest: false }));
    this.scan.renderOrder = 20; this.root.add(this.scan);

    const rayPos = [], count = 24;
    for (let i = 0; i < count; i++) {
      const a = (i / count) * Math.PI * 2;
      const r = s * (0.12 + 0.28 * ((i * 7) % 11) / 10);
      const x = Math.cos(a) * r, z = Math.sin(a) * r;
      rayPos.push(x,y-.05,z,x*.74,this.targetY,z*.74);
    }
    const rayGeo = new THREE.BufferGeometry();
    rayGeo.setAttribute('position', new THREE.Float32BufferAttribute(rayPos, 3));
    this.rayMat = new THREE.LineBasicMaterial({ color: T.pulseFwd, transparent: true, opacity: 0.16, depthWrite: false });
    this.rays = new THREE.LineSegments(rayGeo, this.rayMat); this.root.add(this.rays);

    this.carrierCount = 48;
    this.carrierPos = new Float32Array(this.carrierCount * 3);
    const cg = new THREE.BufferGeometry();
    cg.setAttribute('position', new THREE.BufferAttribute(this.carrierPos, 3).setUsage(THREE.DynamicDrawUsage));
    this.carriers = new THREE.Points(cg, new THREE.PointsMaterial({ color: T.accent, size: 0.12, sizeAttenuation: true,
      transparent: true, opacity: 0.92, depthTest: false, depthWrite: false }));
    this.carriers.renderOrder = 25; this.root.add(this.carriers);

    const label = textSprite('INPUT / PROBE INJECTION', { color: T.accent, height: 0.68, align: 'left', weight: 600 });
    label.position.set(-h, y + 0.45, -h); this.root.add(label);
    this.sampleLabel = textSprite('sample 000', { color: T.ink2, height: 0.52, align: 'right' });
    this.sampleLabel.position.set(h, y + 0.42, -h); this.root.add(this.sampleLabel);
  }

  _drawFallback(label) {
    const c = this.textureCanvas, g = c.getContext('2d');
    g.fillStyle = '#050505'; g.fillRect(0, 0, c.width, c.height);
    g.strokeStyle = '#5b4b18'; g.lineWidth = 1;
    for (let p = 0; p <= 256; p += 32) { g.beginPath(); g.moveTo(p,0); g.lineTo(p,256); g.stroke(); g.beginPath(); g.moveTo(0,p); g.lineTo(256,p); g.stroke(); }
    g.fillStyle = '#f2c230'; g.font = '600 15px sans-serif'; g.textAlign = 'center'; g.fillText(label, 128, 132);
    this.texture.needsUpdate = true;
  }

  async _loadProbe() {
    try {
      this.meta = await this.client.probeMeta();
      if (this.meta?.input_kind === 'image' && this.meta.sheet) {
        this.sheetImage = new Image();
        this.sheetImage.decoding = 'async';
        await new Promise((resolve, reject) => { this.sheetImage.onload = resolve; this.sheetImage.onerror = reject; this.sheetImage.src = this.client.probeUrl('sheet.png'); });
        this._drawSample(0);
        return 'image';
      }
      const text = await this.client.probeText();
      this.textSamples = text?.samples ?? [];
      if (this.textSamples.length) { this._drawText(0); return 'text'; }
    } catch (error) { console.warn('[neuralmap] input deck probe unavailable', error); }
    this._drawFallback('SYNTHETIC INPUT FIELD');
    return 'synthetic';
  }

  _drawSample(index) {
    const crop = probeTileRect(this.meta?.sheet, index); if (!crop || !this.sheetImage) return;
    const c = this.textureCanvas, g = c.getContext('2d');
    g.imageSmoothingEnabled = false; g.fillStyle = '#050505'; g.fillRect(0,0,c.width,c.height);
    const pad = 18; g.drawImage(this.sheetImage, crop.x,crop.y,crop.width,crop.height,pad,pad,c.width-pad*2,c.height-pad*2);
    g.strokeStyle = '#f2c230'; g.lineWidth = 3; g.strokeRect(pad-1,pad-1,c.width-pad*2+2,c.height-pad*2+2);
    this.texture.needsUpdate = true; this._setSampleLabel(index);
  }

  _drawText(index) {
    const text = String(this.textSamples[index] ?? '');
    const c = this.textureCanvas, g = c.getContext('2d');
    g.fillStyle='#050505'; g.fillRect(0,0,c.width,c.height); g.strokeStyle='#5b4b18'; g.strokeRect(12,12,232,232);
    g.fillStyle='#f2c230'; g.font='18px monospace'; g.textAlign='left';
    const words=text.split(/\s+/); let line='', y=45;
    for (const word of words) { const next=`${line} ${word}`.trim(); if (g.measureText(next).width>210) { g.fillText(line,23,y); line=word; y+=25; } else line=next; }
    g.fillText(line,23,y); this.texture.needsUpdate=true; this._setSampleLabel(index);
  }

  _setSampleLabel(index) {
    // Replacing a tiny sprite every two seconds is cheaper and crisper than a dynamic atlas texture.
    const old = this.sampleLabel, T = tokens();
    const next = textSprite(`sample ${String(index).padStart(3,'0')}`, { color:T.ink2,height:.52,align:'right' });
    next.position.copy(old.position); this.root.add(next); this.root.remove(old); old.material.map?.dispose(); old.material.dispose();
    this.sampleLabel = next;
  }

  pulse() { this.burst = 1; }

  tick(dt) {
    this.time += dt; this.burst = Math.max(0, this.burst - dt * 1.5);
    const h = this.size / 2;
    this.scan.position.z = -h + ((this.time * 0.42) % 1) * this.size;
    this.scan.material.opacity = 0.45 + 0.5 * (0.5 + 0.5 * Math.sin(this.time * 8));
    this.rayMat.opacity = 0.12 + this.burst * 0.55;
    for (let i = 0; i < this.carrierCount; i++) {
      const phase = (this.time * (0.45 + this.burst * 0.65) + i / this.carrierCount) % 1;
      const a = (i / this.carrierCount) * Math.PI * 2, r = this.size * (0.1 + 0.3 * ((i * 7) % 13) / 12);
      const x = Math.cos(a)*r, z = Math.sin(a)*r, o=i*3;
      this.carrierPos[o]=x*(1-.26*phase); this.carrierPos[o+1]=this.deckY+(this.targetY-this.deckY)*phase; this.carrierPos[o+2]=z*(1-.26*phase);
    }
    this.carriers.geometry.attributes.position.needsUpdate = true;
    this._sampleClock += dt;
    const count = this.meta?.sheet?.count ?? this.textSamples?.length ?? 0;
    if (count && this._sampleClock > 2.4) {
      this._sampleClock=0; this.sample=(this.sample+1)%Math.min(count,32);
      if (this.sheetImage) this._drawSample(this.sample); else this._drawText(this.sample);
    }
  }

  dispose() {
    this.root.parent?.remove(this.root);
    this.root.traverse((o) => { o.geometry?.dispose?.(); if (o.material) { o.material.map?.dispose?.(); o.material.dispose?.(); } });
    this.texture.dispose();
  }
}
