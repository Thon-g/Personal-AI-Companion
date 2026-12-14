import * as THREE from "three";
import type { VRM } from "@pixiv/three-vrm";
import { loadMixamoAnimation } from "./loadMixamoAnimation";
import { loadVrmAnimation } from "./loadVrmAnimation";

function isIdleAnimationPath(relativePath: string): boolean {
  const filename = relativePath.split("/").pop() ?? relativePath;
  const stem = filename.replace(/\.[^.]+$/, "").toLowerCase();
  return stem === "idle" || stem.includes("idle");
}

function hasHumanoidBoneTracks(clip: THREE.AnimationClip): boolean {
  return clip.tracks.some((track) => {
    const lower = track.name.toLowerCase();
    return !lower.includes("expression") && !lower.includes("morphtarget");
  });
}

export class AnimationController {
  private vrm: VRM | null = null;
  private mixer: THREE.AnimationMixer | null = null;
  private clipCache = new Map<string, THREE.AnimationClip>();
  private currentBodyAction: THREE.AnimationAction | null = null;
  private currentOverlayAction: THREE.AnimationAction | null = null;
  private idleAnimation = "NEU/Idle.fbx";
  private activeAnimation = "";
  private pendingAnimation = "";
  private bodyAnimation = "";
  private overlayAnimation = "";
  private playSeq = 0;
  private resolveFallbackUrl: ((assetPath: string) => string) | null = null;
  private listener: ((animationPath: string) => void) | null = null;
  private expressiveFinishedListener: ((animationPath: string) => void) | null = null;

  private readonly onMixerFinished = (event: {
    action: THREE.AnimationAction;
  }) => {
    if (event.action === this.currentBodyAction && this.idleAnimation) {
      const finishedAnim = this.bodyAnimation || this.activeAnimation;
      if (finishedAnim && !isIdleAnimationPath(finishedAnim)) {
        event.action.clampWhenFinished = false;
        this.bodyAnimation = "";
        void this.play(this.idleAnimation, true);
        if (!this.currentOverlayAction) {
          this.expressiveFinishedListener?.(finishedAnim);
        }
      }
    } else if (event.action === this.currentOverlayAction) {
      const finishedAnim = this.overlayAnimation || this.activeAnimation;
      event.action.clampWhenFinished = false;
      event.action.fadeOut(0.35);
      this.currentOverlayAction = null;
      this.overlayAnimation = "";
      if (!this.isPlayingExpressiveAnimation() && this.idleAnimation) {
        this.activeAnimation = this.idleAnimation;
        this.listener?.(this.idleAnimation);
      }
      if (finishedAnim && !isIdleAnimationPath(finishedAnim)) {
        this.expressiveFinishedListener?.(finishedAnim);
      }
    }
  };

  setFallbackUrlResolver(resolver: ((assetPath: string) => string) | null): void {
    this.resolveFallbackUrl = resolver;
  }

  setListener(listener: ((animationPath: string) => void) | null): void {
    this.listener = listener;
  }

  setExpressiveFinishedListener(
    listener: ((animationPath: string) => void) | null
  ): void {
    this.expressiveFinishedListener = listener;
  }

  setIdleAnimation(idlePath: string): void {
    if (idlePath.trim()) {
      this.idleAnimation = idlePath.trim();
    }
  }

  getIdleAnimation(): string {
    return this.idleAnimation;
  }

  getActiveAnimation(): string {
    return this.activeAnimation;
  }

  isPlayingExpressiveAnimation(): boolean {
    const current = this.pendingAnimation || this.activeAnimation;
    if (!current) return false;
    return !isIdleAnimationPath(current);
  }

  bindVrm(vrm: VRM): void {
    if (this.mixer) {
      this.mixer.removeEventListener("finished", this.onMixerFinished);
      this.mixer.stopAllAction();
    }
    this.vrm = vrm;
    this.mixer = new THREE.AnimationMixer(vrm.scene);
    this.mixer.addEventListener("finished", this.onMixerFinished);
    this.clipCache.clear();
    this.currentBodyAction = null;
    this.currentOverlayAction = null;
    this.activeAnimation = "";
    this.pendingAnimation = "";
    this.bodyAnimation = "";
    this.overlayAnimation = "";
  }

  update(delta: number): void {
    this.mixer?.update(delta);
  }

  dispose(): void {
    if (this.mixer) {
      this.mixer.removeEventListener("finished", this.onMixerFinished);
      this.mixer.stopAllAction();
      this.mixer = null;
    }
    this.clipCache.clear();
    this.currentBodyAction = null;
    this.currentOverlayAction = null;
    this.activeAnimation = "";
    this.pendingAnimation = "";
    this.bodyAnimation = "";
    this.overlayAnimation = "";
    this.vrm = null;
  }

  async play(animationPath: string, forceLoop?: boolean): Promise<void> {
    if (!this.vrm || !this.mixer || !animationPath.trim()) {
      return;
    }

    const cleanPath = animationPath.replace(/^\/+/, "");
    const requestSeq = ++this.playSeq;
    const loop = forceLoop ?? isIdleAnimationPath(cleanPath);
    this.pendingAnimation = cleanPath;

    let clip: THREE.AnimationClip;
    try {
      clip = await this.loadClip(cleanPath, this.vrm);
    } catch {
      if (requestSeq === this.playSeq) {
        this.pendingAnimation = "";
      }
      return;
    }

    if (requestSeq !== this.playSeq || !this.mixer || !this.vrm) {
      return;
    }
    this.pendingAnimation = "";

    const action = this.mixer.clipAction(clip);
    const isBodyTrack = hasHumanoidBoneTracks(clip);

    if (isBodyTrack) {
      if (this.currentOverlayAction) {
        this.currentOverlayAction.clampWhenFinished = false;
        this.currentOverlayAction.fadeOut(0.3);
        this.currentOverlayAction = null;
        this.overlayAnimation = "";
      }
      if (loop && this.currentBodyAction === action && action.isRunning()) {
        this.bodyAnimation = cleanPath;
        this.activeAnimation = cleanPath;
        this.listener?.(cleanPath);
        return;
      }
    } else if (
      loop &&
      this.currentOverlayAction === action &&
      action.isRunning()
    ) {
      this.overlayAnimation = "";
      this.activeAnimation = cleanPath;
      this.listener?.(cleanPath);
      return;
    }

    action.reset();
    if (loop) {
      action.setLoop(THREE.LoopRepeat, Infinity);
      action.clampWhenFinished = false;
    } else {
      action.setLoop(THREE.LoopOnce, 1);
      action.clampWhenFinished = true;
    }
    action.enabled = true;
    action.play();

    if (isBodyTrack) {
      if (this.currentBodyAction && this.currentBodyAction !== action) {
        this.currentBodyAction.crossFadeTo(action, 0.4, false);
      }
      this.currentBodyAction = action;
      this.bodyAnimation = cleanPath;
    } else {
      if (this.currentOverlayAction && this.currentOverlayAction !== action) {
        this.currentOverlayAction.crossFadeTo(action, 0.35, false);
      }
      this.currentOverlayAction = action;
      this.overlayAnimation = loop ? "" : cleanPath;
    }

    this.activeAnimation = cleanPath;
    this.listener?.(cleanPath);
  }

  async returnToIdle(fadeSeconds = 0.45): Promise<void> {
    if (!this.vrm || !this.mixer) return;

    if (this.currentOverlayAction) {
      this.currentOverlayAction.clampWhenFinished = false;
      this.currentOverlayAction.fadeOut(fadeSeconds);
      this.currentOverlayAction = null;
    }
    this.overlayAnimation = "";

    if (this.currentBodyAction) {
      this.currentBodyAction.clampWhenFinished = false;
    }

    if (
      this.idleAnimation &&
      (this.pendingAnimation ||
        !isIdleAnimationPath(this.activeAnimation) ||
        this.bodyAnimation !== this.idleAnimation)
    ) {
      await this.play(this.idleAnimation, true);
    }
  }

  private async loadClip(
    cleanPath: string,
    vrm: VRM
  ): Promise<THREE.AnimationClip> {
    const cached = this.clipCache.get(cleanPath);
    if (cached) {
      return cached;
    }

    const localUrl = cleanPath.startsWith("animations/")
      ? `/${cleanPath}`
      : `/animations/${cleanPath}`;
    const candidateUrls = [localUrl];
    if (this.resolveFallbackUrl) {
      candidateUrls.push(this.resolveFallbackUrl(cleanPath));
    }

    let lastError: unknown;
    for (const url of candidateUrls) {
      try {
        const lower = cleanPath.toLowerCase();
        const clip = lower.endsWith(".vrma")
          ? await loadVrmAnimation(url, vrm)
          : await loadMixamoAnimation(url, vrm);
        this.clipCache.set(cleanPath, clip);
        return clip;
      } catch (err) {
        lastError = err;
      }
    }

    throw lastError ?? new Error(`Failed to load animation: ${cleanPath}`);
  }
}
