// React StrictMode can dispose one viewport while its GLTF request is still
// loading. A late callback must not replace the next viewport's active rig.
export function disposeModel(model) {
  model?.traverse((node) => {
    node.geometry?.dispose();
    const materials = Array.isArray(node.material) ? node.material : [node.material];
    for (const material of materials) material?.dispose();
  });
}

export function loadAvatarModel(loader, url, onLoad, onError) {
  let active = true;
  loader.load(url, (gltf) => {
    if (!active) {
      disposeModel(gltf.scene);
      return;
    }
    onLoad(gltf);
  }, undefined, (error) => {
    if (active) onError(error);
  });
  return () => { active = false; };
}
