import type * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import type { VRM } from "@pixiv/three-vrm";
import {
  VRMAnimationLoaderPlugin,
  createVRMAnimationClip,
} from "@pixiv/three-vrm-animation";

export async function loadVrmAnimation(
  url: string,
  vrm: VRM
): Promise<THREE.AnimationClip> {
  const loader = new GLTFLoader();
  loader.register((parser) => new VRMAnimationLoaderPlugin(parser));

  const gltf = await loader.loadAsync(url);
  const vrmAnimations = gltf.userData.vrmAnimations as
    | Parameters<typeof createVRMAnimationClip>[0][]
    | undefined;

  if (!vrmAnimations || vrmAnimations.length === 0) {
    throw new Error(`No VRM animation data found in: ${url}`);
  }

  return createVRMAnimationClip(vrmAnimations[0], vrm);
}
