import * as THREE from "three";
import {
  VRMLookAt,
  type VRMHumanoid,
  type VRMLookAtApplier,
} from "@pixiv/three-vrm";

const _targetWorldPos = new THREE.Vector3();

export class VRMSmoothLookAt extends VRMLookAt {
  smoothFactor = 10.0;
  yawLimit = 65.0;
  pitchLimit = 45.0;

  private yawDamped = 0.0;
  private pitchDamped = 0.0;

  constructor(humanoid: VRMHumanoid, applier: VRMLookAtApplier) {
    super(humanoid, applier);
  }

  override update(delta: number): void {
    if (this.target && this.autoUpdate) {
      this.lookAt(this.target.getWorldPosition(_targetWorldPos));

      const clampedYaw = THREE.MathUtils.clamp(this._yaw, -this.yawLimit, this.yawLimit);
      const clampedPitch = THREE.MathUtils.clamp(
        this._pitch,
        -this.pitchLimit,
        this.pitchLimit
      );

      const alpha = 1.0 - Math.exp(-this.smoothFactor * Math.max(0, delta));
      this.yawDamped += (clampedYaw - this.yawDamped) * alpha;
      this.pitchDamped += (clampedPitch - this.pitchDamped) * alpha;

      this.applier.applyYawPitch(this.yawDamped, this.pitchDamped);
      this._needsUpdate = false;
      return;
    }

    if (this._needsUpdate) {
      this._needsUpdate = false;
      this.applier.applyYawPitch(this._yaw, this._pitch);
    }
  }
}
