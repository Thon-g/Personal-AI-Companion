import type { VRM } from "@pixiv/three-vrm";
import type {
  ExpressionControlMode,
  ExpressionStateSnapshot,
} from "../types/assistant";

const VISEME_EXPRESSIONS = new Set(["aa", "ih", "ou", "ee", "oh"]);
const LOOK_EXPRESSIONS = new Set(["lookUp", "lookDown", "lookLeft", "lookRight"]);

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export function buildMoodExpressionTargets(params: {
  mood: string;
  userEmotion?: string;
  intensity?: number;
  relationshipTier?: string;
}): Record<string, number> {
  const mood = (params.mood || "neutral").toLowerCase();
  const emotion = (params.userEmotion || mood).toLowerCase();
  const intensity = clamp01(params.intensity ?? 0.65);
  const tier = (params.relationshipTier || "neutral").toLowerCase();

  switch (mood) {
    case "happy":
      return {
        happy: clamp01(0.35 + intensity * 0.5),
        relaxed: tier === "warm" || tier === "close" ? 0.25 : 0.1,
      };
    case "excited":
      return {
        happy: clamp01(0.6 + intensity * 0.35),
        surprised: clamp01(0.18 + intensity * 0.2),
      };
    case "curious":
      return {
        surprised: clamp01(0.2 + intensity * 0.25),
        relaxed: 0.15,
      };
    case "sad":
      return {
        sad: clamp01(0.45 + intensity * 0.45),
      };
    case "annoyed":
      return {
        angry: clamp01(0.28 + intensity * 0.28),
      };
    case "angry":
      return {
        angry: clamp01(0.6 + intensity * 0.35),
      };
    case "neutral":
    default: {
      if (emotion === "happy" && (tier === "warm" || tier === "close")) {
        return { relaxed: 0.25, happy: 0.12 };
      }
      if (tier === "warm" || tier === "close") {
        return { relaxed: 0.18 };
      }
      return { neutral: 0.2 };
    }
  }
}

export class FacialExpressionController {
  private mode: ExpressionControlMode = "auto";
  private activeMood = "neutral";
  private availableExpressions: string[] = [];
  private autoTargets: Record<string, number> = {};
  private manualTargets: Record<string, number> = {};
  private visemeTargets: Record<string, number> = {};
  private currentWeights: Record<string, number> = {};
  private autoBlinkEnabled = true;
  private lookAtEnabled = true;
  private autoResetAtMs: number | null = null;
  private listener: ((snapshot: ExpressionStateSnapshot) => void) | null = null;
  private lastNotifyTime = 0;

  setListener(listener: ((snapshot: ExpressionStateSnapshot) => void) | null): void {
    this.listener = listener;
  }

  bindVrm(vrm: VRM): void {
    this.currentWeights = {};
    this.availableExpressions = [];
    const manager = vrm.expressionManager;
    if (manager) {
      const discovered = new Set<string>();
      for (const expr of manager.expressions) {
        if (expr.expressionName) {
          discovered.add(expr.expressionName);
        }
      }
      if (manager.expressionMap) {
        for (const name of Object.keys(manager.expressionMap)) {
          discovered.add(name);
        }
      }
      this.availableExpressions = Array.from(discovered).sort((a, b) =>
        a.localeCompare(b)
      );
      for (const name of this.availableExpressions) {
        this.currentWeights[name] = 0;
      }
    }
    this.emitSnapshot(true);
  }

  setMode(mode: ExpressionControlMode): void {
    this.mode = mode;
    if (mode === "manual") {
      this.autoResetAtMs = null;
    }
    this.emitSnapshot(true);
  }

  getMode(): ExpressionControlMode {
    return this.mode;
  }

  setAutoBlinkEnabled(enabled: boolean): void {
    this.autoBlinkEnabled = enabled;
    this.emitSnapshot(true);
  }

  setLookAtEnabled(enabled: boolean): void {
    this.lookAtEnabled = enabled;
    this.emitSnapshot(true);
  }

  isManualBlinkActive(): boolean {
    if (this.mode !== "manual") return false;
    return (
      (this.manualTargets.blink ?? 0) > 0 ||
      (this.manualTargets.blinkLeft ?? 0) > 0 ||
      (this.manualTargets.blinkRight ?? 0) > 0 ||
      !this.autoBlinkEnabled
    );
  }

  applyAssistantState(params: {
    assistantMood: string;
    userEmotion?: string;
    emotionIntensity?: number;
    relationshipTier?: string;
  }): void {
    this.autoResetAtMs = null;
    this.activeMood = params.assistantMood || "neutral";
    this.autoTargets = buildMoodExpressionTargets({
      mood: this.activeMood,
      userEmotion: params.userEmotion,
      intensity: params.emotionIntensity,
      relationshipTier: params.relationshipTier,
    });
    this.emitSnapshot(true);
  }

  scheduleAutoReset(delayMs = 2200): void {
    if (this.mode !== "auto") {
      this.autoResetAtMs = null;
      return;
    }
    this.autoResetAtMs = performance.now() + Math.max(0, delayMs);
  }

  cancelAutoReset(): void {
    this.autoResetAtMs = null;
  }

  resetToNeutral(): void {
    this.autoResetAtMs = null;
    if (this.mode !== "auto") return;
    this.activeMood = "neutral";
    this.autoTargets = buildMoodExpressionTargets({
      mood: "neutral",
      intensity: 0.3,
      relationshipTier: "neutral",
    });
    this.emitSnapshot(true);
  }

  setManualExpression(name: string, weight: number): void {
    this.mode = "manual";
    this.manualTargets[name] = clamp01(weight);
    this.emitSnapshot(true);
  }

  applyManualPreset(moodPreset: string, intensity = 0.8): void {
    this.mode = "manual";
    this.activeMood = moodPreset;
    const rawTargets = buildMoodExpressionTargets({
      mood: moodPreset,
      intensity,
      relationshipTier: "warm",
    });
    const nextManual: Record<string, number> = {};
    for (const [k, v] of Object.entries(rawTargets)) {
      nextManual[k] = clamp01(v);
    }
    this.manualTargets = nextManual;
    this.emitSnapshot(true);
  }

  resetManualWeights(): void {
    this.manualTargets = {};
    this.emitSnapshot(true);
  }

  setVisemeWeight(viseme: string, weight: number): void {
    if (VISEME_EXPRESSIONS.has(viseme)) {
      this.visemeTargets[viseme] = clamp01(weight);
    }
  }

  update(vrm: VRM, delta: number, timestampMs: number): void {
    const manager = vrm.expressionManager;
    if (!manager) return;

    if (
      this.mode === "auto" &&
      this.autoResetAtMs !== null &&
      timestampMs >= this.autoResetAtMs
    ) {
      this.resetToNeutral();
    }

    const activeSource = this.mode === "manual" ? this.manualTargets : this.autoTargets;
    const lerpAlpha = 1 - Math.exp(-8 * Math.max(0, delta));

    for (const name of this.availableExpressions) {
      if (LOOK_EXPRESSIONS.has(name)) continue;

      if (name === "blink" || name === "blinkLeft" || name === "blinkRight") {
        if (this.mode === "manual" && this.manualTargets[name] !== undefined) {
          const nextVal = this.manualTargets[name];
          this.currentWeights[name] = nextVal;
          manager.setValue(name, nextVal);
        } else if (!this.autoBlinkEnabled) {
          this.currentWeights[name] = 0;
          manager.setValue(name, 0);
        }
        continue;
      }

      if (VISEME_EXPRESSIONS.has(name)) {
        const manualMouth =
          this.mode === "manual" ? (this.manualTargets[name] ?? 0) : 0;
        const targetMouth = Math.max(manualMouth, this.visemeTargets[name] ?? 0);
        const cur = this.currentWeights[name] ?? 0;
        const nextVal = cur + (targetMouth - cur) * Math.min(1, delta * 18);
        this.currentWeights[name] = nextVal;
        manager.setValue(name, nextVal);
        continue;
      }

      const target = clamp01(activeSource[name] ?? 0);
      const cur = this.currentWeights[name] ?? 0;
      const nextVal = cur + (target - cur) * lerpAlpha;
      this.currentWeights[name] = nextVal;
      manager.setValue(name, nextVal);
    }

    if (timestampMs - this.lastNotifyTime > 120) {
      this.lastNotifyTime = timestampMs;
      this.emitSnapshot(false);
    }
  }

  getSnapshot(): ExpressionStateSnapshot {
    return {
      mode: this.mode,
      activeMood: this.activeMood,
      availableExpressions: [...this.availableExpressions],
      weights: { ...this.currentWeights },
      manualWeights: { ...this.manualTargets },
      autoBlinkEnabled: this.autoBlinkEnabled,
      lookAtEnabled: this.lookAtEnabled,
    };
  }

  private emitSnapshot(force: boolean): void {
    if (!this.listener) return;
    if (force) {
      this.lastNotifyTime = performance.now();
    }
    this.listener(this.getSnapshot());
  }
}
