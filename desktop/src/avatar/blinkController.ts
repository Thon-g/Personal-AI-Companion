import type { VRM } from "@pixiv/three-vrm";

type BlinkPhase = "wait" | "closing" | "hold" | "opening";

export class BlinkController {
  private enabled = true;
  private nextBlinkDelay = 2 + Math.random() * 3;
  private timer = 0;
  private value = 0;
  private phase: BlinkPhase = "wait";

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    if (!enabled) {
      this.value = 0;
      this.phase = "wait";
      this.timer = 0;
    }
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  update(vrm: VRM, delta: number, manualOverride = false): void {
    if (!vrm.expressionManager || !this.enabled || manualOverride) {
      return;
    }

    this.timer += delta;

    if (this.phase === "wait" && this.timer >= this.nextBlinkDelay) {
      this.phase = "closing";
      this.timer = 0;
    } else if (this.phase === "closing") {
      this.value += delta * 9;
      if (this.value >= 1.0) {
        this.value = 1.0;
        this.phase = "hold";
        this.timer = 0;
      }
    } else if (this.phase === "hold") {
      if (this.timer >= 0.05) {
        this.phase = "opening";
        this.timer = 0;
      }
    } else if (this.phase === "opening") {
      this.value -= delta * 6;
      if (this.value <= 0.0) {
        this.value = 0.0;
        this.phase = "wait";
        this.nextBlinkDelay = 2.2 + Math.random() * 3.4;
        this.timer = 0;
      }
    }

    vrm.expressionManager.setValue("blink", this.value);
  }
}
