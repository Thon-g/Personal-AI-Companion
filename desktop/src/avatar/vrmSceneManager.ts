import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { VRM, VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";
import { AnimationController } from "./animationController";
import { BlinkController } from "./blinkController";
import { FacialExpressionController } from "./expressionController";
import { VRMSmoothLookAt } from "./lookAtController";

export type CameraPreset = "full" | "upper" | "face";

export class VrmSceneManager {
  readonly expressions = new FacialExpressionController();
  readonly animations = new AnimationController();
  readonly blink = new BlinkController();

  private container: HTMLElement | null = null;
  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private camera: THREE.PerspectiveCamera | null = null;
  private controls: OrbitControls | null = null;
  private currentVrm: VRM | null = null;
  private smoothLookAt: VRMSmoothLookAt | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private frameId: number | null = null;
  private lastTimestamp = 0;
  private headHeight = 1.42;

  mount(container: HTMLElement): void {
    this.container = container;
    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 320);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const camera = new THREE.PerspectiveCamera(28, width / height, 0.1, 25);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 0.45;
    controls.maxDistance = 5.5;

    const scene = new THREE.Scene();

    const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x334155, 1.35);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 2.1);
    keyLight.position.set(1.2, 1.9, 2.2);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.9);
    rimLight.position.set(-1.5, 1.4, -1.6);
    scene.add(rimLight);

    this.renderer = renderer;
    this.camera = camera;
    this.controls = controls;
    this.scene = scene;

    this.setCameraPreset("upper");

    this.resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry || !this.renderer || !this.camera) return;
      const w = Math.max(entry.contentRect.width, 1);
      const h = Math.max(entry.contentRect.height, 1);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    });
    this.resizeObserver.observe(container);

    this.lastTimestamp = performance.now();
    this.startLoop();
  }

  async loadVrm(url: string): Promise<VRM> {
    if (!this.scene || !this.camera) {
      throw new Error("VRM scene is not mounted");
    }

    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    const gltf = await loader.loadAsync(url);
    const vrm = gltf.userData.vrm as VRM | undefined;
    if (!vrm) {
      throw new Error(`Invalid VRM file: ${url}`);
    }

    VRMUtils.removeUnnecessaryVertices(gltf.scene);
    VRMUtils.combineSkeletons(gltf.scene);
    VRMUtils.rotateVRM0(vrm);

    vrm.scene.traverse((obj) => {
      obj.frustumCulled = false;
    });

    if (this.currentVrm) {
      this.scene.remove(this.currentVrm.scene);
      VRMUtils.deepDispose(this.currentVrm.scene);
    }

    this.currentVrm = vrm;
    this.scene.add(vrm.scene);

    if (vrm.lookAt) {
      const smoothLookAt = new VRMSmoothLookAt(vrm.humanoid, vrm.lookAt.applier);
      smoothLookAt.copy(vrm.lookAt);
      smoothLookAt.autoUpdate = true;
      smoothLookAt.target = this.camera;
      vrm.lookAt.autoUpdate = false;
      this.smoothLookAt = smoothLookAt;
    } else {
      this.smoothLookAt = null;
    }

    this.updateHeadHeight(vrm);
    this.expressions.bindVrm(vrm);
    this.animations.bindVrm(vrm);

    const idleAnim = this.animations.getIdleAnimation();
    if (idleAnim) {
      await this.animations.play(idleAnim, true);
    }

    this.setCameraPreset("upper");
    return vrm;
  }

  setLookAtEnabled(enabled: boolean): void {
    this.expressions.setLookAtEnabled(enabled);
    if (this.smoothLookAt && this.camera) {
      this.smoothLookAt.autoUpdate = enabled;
      this.smoothLookAt.target = enabled ? this.camera : null;
    }
  }

  setCameraPreset(preset: CameraPreset): void {
    if (!this.camera || !this.controls) return;
    const h = this.headHeight;
    if (preset === "face") {
      this.camera.position.set(0, h + 0.02, 0.72);
      this.controls.target.set(0, h - 0.01, 0);
    } else if (preset === "full") {
      this.camera.position.set(0, h * 0.74, 2.75);
      this.controls.target.set(0, h * 0.62, 0);
    } else {
      this.camera.position.set(0, h - 0.05, 1.48);
      this.controls.target.set(0, h - 0.2, 0);
    }
    this.controls.update();
  }

  dispose(): void {
    if (this.frameId !== null) {
      cancelAnimationFrame(this.frameId);
      this.frameId = null;
    }
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.animations.dispose();

    if (this.currentVrm && this.scene) {
      this.scene.remove(this.currentVrm.scene);
      VRMUtils.deepDispose(this.currentVrm.scene);
      this.currentVrm = null;
    }

    this.controls?.dispose();
    this.controls = null;
    this.renderer?.dispose();
    if (this.container && this.renderer?.domElement.parentNode === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
    this.renderer = null;
    this.camera = null;
    this.scene = null;
    this.container = null;
  }

  private updateHeadHeight(vrm: VRM): void {
    vrm.scene.updateMatrixWorld(true);
    const headNode = vrm.humanoid?.getNormalizedBoneNode("head");
    if (headNode) {
      const worldPos = new THREE.Vector3();
      headNode.getWorldPosition(worldPos);
      if (worldPos.y > 0.3 && worldPos.y < 3.0) {
        this.headHeight = worldPos.y;
        return;
      }
    }
    this.headHeight = 1.42;
  }

  private startLoop(): void {
    const tick = (now: number) => {
      this.frameId = requestAnimationFrame(tick);
      const delta = Math.min(Math.max((now - this.lastTimestamp) / 1000, 0), 0.1);
      this.lastTimestamp = now;

      this.controls?.update();
      this.animations.update(delta);

      if (this.currentVrm) {
        this.expressions.update(this.currentVrm, delta, now);
        this.blink.update(
          this.currentVrm,
          delta,
          this.expressions.isManualBlinkActive()
        );
        this.smoothLookAt?.update(delta);
        this.currentVrm.update(delta);
      }

      if (this.renderer && this.scene && this.camera) {
        this.renderer.render(this.scene, this.camera);
      }
    };
    this.frameId = requestAnimationFrame(tick);
  }
}
