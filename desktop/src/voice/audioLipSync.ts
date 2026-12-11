import type { FacialExpressionController } from "../avatar/expressionController";

const VISEME_NAMES = ["aa", "ih", "ou", "ee", "oh"] as const;

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export class AudioLipSyncEngine {
  private audioContext: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private timeData: Uint8Array<ArrayBuffer> | null = null;
  private freqData: Uint8Array<ArrayBuffer> | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private connectedStreamId: string | null = null;
  private rafId: number | null = null;
  private smoothedOpen = 0;
  private smoothedOu = 0;
  private smoothedIh = 0;
  private smoothedOh = 0;
  private onLevelChange: ((level: number) => void) | null = null;

  constructor(private readonly expressions: FacialExpressionController) {}

  setLevelListener(listener: ((level: number) => void) | null): void {
    this.onLevelChange = listener;
  }

  private ensureContext(): AudioContext {
    if (!this.audioContext) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      this.audioContext = new AudioCtx();
      this.analyser = this.audioContext.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.smoothingTimeConstant = 0.55;
      const binCount = this.analyser.frequencyBinCount;
      this.timeData = new Uint8Array(new ArrayBuffer(binCount));
      this.freqData = new Uint8Array(new ArrayBuffer(binCount));
    }
    if (this.audioContext.state === "suspended") {
      void this.audioContext.resume();
    }
    return this.audioContext;
  }

  attachMediaStream(stream: MediaStream): void {
    if (this.connectedStreamId === stream.id && this.sourceNode) {
      this.startLoop();
      return;
    }

    const ctx = this.ensureContext();
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // Ignore stale disconnect errors
      }
      this.sourceNode = null;
    }

    const source = ctx.createMediaStreamSource(stream);
    if (this.analyser) {
      source.connect(this.analyser);
    }
    this.sourceNode = source;
    this.connectedStreamId = stream.id;
    this.startLoop();
  }

  resetMouth(): void {
    this.smoothedOpen = 0;
    this.smoothedOu = 0;
    this.smoothedIh = 0;
    this.smoothedOh = 0;
    for (const viseme of VISEME_NAMES) {
      this.expressions.setVisemeWeight(viseme, 0);
    }
    this.onLevelChange?.(0);
  }

  private startLoop(): void {
    if (this.rafId !== null) return;

    const tick = () => {
      this.rafId = requestAnimationFrame(tick);
      if (!this.analyser || !this.timeData || !this.freqData) return;

      this.analyser.getByteTimeDomainData(this.timeData);
      this.analyser.getByteFrequencyData(this.freqData);

      let sumSq = 0;
      for (let i = 0; i < this.timeData.length; i += 1) {
        const sample = (this.timeData[i] - 128) / 128;
        sumSq += sample * sample;
      }
      const rms = Math.sqrt(sumSq / this.timeData.length);
      const rawOpen = clamp01(Math.max(0, rms - 0.008) * 10.5);

      let lowEnergy = 0;
      let midEnergy = 0;
      let highEnergy = 0;
      const bins = this.freqData.length;
      for (let i = 1; i < bins; i += 1) {
        const v = this.freqData[i] / 255;
        if (i < 8) lowEnergy += v;
        else if (i < 24) midEnergy += v;
        else highEnergy += v;
      }
      lowEnergy /= 7;
      midEnergy /= 16;
      highEnergy /= Math.max(1, bins - 24);
      const totalSpec = Math.max(0.001, lowEnergy + midEnergy + highEnergy);

      const targetAa = clamp01(rawOpen * 0.92);
      const targetOh = clamp01(rawOpen * (lowEnergy / totalSpec) * 1.15);
      const targetOu = clamp01(rawOpen * (midEnergy / totalSpec) * 0.65);
      const targetIh = clamp01(rawOpen * (highEnergy / totalSpec) * 0.85);

      this.smoothedOpen = this.smoothedOpen * 0.58 + targetAa * 0.42;
      this.smoothedOh = this.smoothedOh * 0.62 + targetOh * 0.38;
      this.smoothedOu = this.smoothedOu * 0.65 + targetOu * 0.35;
      this.smoothedIh = this.smoothedIh * 0.65 + targetIh * 0.35;

      this.expressions.setVisemeWeight("aa", this.smoothedOpen);
      this.expressions.setVisemeWeight("oh", this.smoothedOh * 0.55);
      this.expressions.setVisemeWeight("ou", this.smoothedOu * 0.35);
      this.expressions.setVisemeWeight("ih", this.smoothedIh * 0.4);
      this.expressions.setVisemeWeight("ee", this.smoothedIh * 0.2);

      this.onLevelChange?.(this.smoothedOpen);
    };

    this.rafId = requestAnimationFrame(tick);
  }

  dispose(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.resetMouth();
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // Ignore disconnect error on teardown
      }
      this.sourceNode = null;
    }
    this.connectedStreamId = null;
    if (this.audioContext) {
      void this.audioContext.close().catch(() => {});
      this.audioContext = null;
    }
    this.analyser = null;
    this.timeData = null;
    this.freqData = null;
  }
}
