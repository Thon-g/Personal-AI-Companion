import * as THREE from "three";
import { FBXLoader } from "three/addons/loaders/FBXLoader.js";
import type { VRM } from "@pixiv/three-vrm";
import { MIXAMO_VRM_RIG_MAP } from "./mixamoRigMap";

export async function loadMixamoAnimation(
  url: string,
  vrm: VRM
): Promise<THREE.AnimationClip> {
  const loader = new FBXLoader();
  const asset = await loader.loadAsync(url);

  const clip =
    THREE.AnimationClip.findByName(asset.animations, "mixamo.com") ??
    asset.animations[0];

  if (!clip) {
    throw new Error(`No animation clip found in FBX: ${url}`);
  }

  const tracks: THREE.KeyframeTrack[] = [];
  const restRotationInverse = new THREE.Quaternion();
  const parentRestWorldRotation = new THREE.Quaternion();
  const quatA = new THREE.Quaternion();

  const mixamoHips = asset.getObjectByName("mixamorigHips");
  const motionHipsHeight = mixamoHips?.position.y || 1;
  const vrmHipsHeight =
    vrm.humanoid?.normalizedRestPose?.hips?.position?.[1] ?? 1;
  const hipsPositionScale = vrmHipsHeight / motionHipsHeight;
  const isVrm0 = vrm.meta?.metaVersion === "0";

  for (const track of clip.tracks) {
    const trackSplitted = track.name.split(".");
    const mixamoRigName = trackSplitted[0];
    const propertyName = trackSplitted[1];
    const vrmBoneName = MIXAMO_VRM_RIG_MAP[mixamoRigName];
    if (!vrmBoneName || !propertyName) {
      continue;
    }

    const vrmNodeName = vrm.humanoid?.getNormalizedBoneNode(vrmBoneName)?.name;
    const mixamoRigNode = asset.getObjectByName(mixamoRigName);
    if (!vrmNodeName || !mixamoRigNode || !mixamoRigNode.parent) {
      continue;
    }

    mixamoRigNode.getWorldQuaternion(restRotationInverse).invert();
    mixamoRigNode.parent.getWorldQuaternion(parentRestWorldRotation);

    if (track instanceof THREE.QuaternionKeyframeTrack) {
      const transformedValues = new Float32Array(track.values.length);
      for (let i = 0; i < track.values.length; i += 4) {
        quatA.fromArray(track.values, i);
        quatA.premultiply(parentRestWorldRotation).multiply(restRotationInverse);
        quatA.toArray(transformedValues, i);
      }

      for (let i = 0; i < transformedValues.length; i += 1) {
        if (isVrm0 && i % 2 === 0) {
          transformedValues[i] = -transformedValues[i];
        }
      }

      tracks.push(
        new THREE.QuaternionKeyframeTrack(
          `${vrmNodeName}.${propertyName}`,
          track.times,
          transformedValues
        )
      );
    } else if (track instanceof THREE.VectorKeyframeTrack) {
      const scaledValues = new Float32Array(track.values.length);
      for (let i = 0; i < track.values.length; i += 1) {
        const sign = isVrm0 && i % 3 !== 1 ? -1 : 1;
        scaledValues[i] = track.values[i] * sign * hipsPositionScale;
      }
      tracks.push(
        new THREE.VectorKeyframeTrack(
          `${vrmNodeName}.${propertyName}`,
          track.times,
          scaledValues
        )
      );
    }
  }

  return new THREE.AnimationClip(url, clip.duration, tracks);
}
