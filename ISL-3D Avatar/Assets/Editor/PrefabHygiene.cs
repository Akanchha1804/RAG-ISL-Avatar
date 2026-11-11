// Previewing a sign moves bones that live on a prefab instance. Unity records
// every moved transform as a prefab override, and putting the pose back restores
// the values but leaves the override records behind - so the next scene save
// bakes them into the scene file. That is how ~830 lines of bone rotations ended
// up in SampleScene.unity once.
//
// The rule enforced here: bone rotations are never part of the override list we
// put back. A session snapshots the list before any posing, drops the rotation
// entries, and restores that filtered list afterwards. Everything else - the
// instance root's own transform, component overrides, added components - is
// preserved exactly, so unrelated scene work is never touched.
//
// Unity only reports and accepts override lists on the outermost prefab instance
// root. The avatar (model_isl) is a child inside that root, not the root itself,
// so every call resolves the root first. Passing a child returned an empty list,
// which is why an earlier cleanup pass reported "stripped 0" while the scene
// still held the overrides.
using System.Collections.Generic;
using UnityEditor;
using UnityEngine;

public sealed class PrefabHygiene
{
    readonly GameObject instanceRoot;
    readonly PropertyModification[] baseline;
    bool ended;

    PrefabHygiene(GameObject root)
    {
        instanceRoot = ResolveRoot(root);
        if (instanceRoot != null)
        {
            var current = PrefabUtility.GetPropertyModifications(instanceRoot)
                          ?? new PropertyModification[0];
            baseline = Filter(current, instanceRoot, out _);
        }
    }

    public static PrefabHygiene Begin(GameObject root)
    {
        return new PrefabHygiene(root);
    }

    static GameObject ResolveRoot(GameObject go)
    {
        if (go == null || !PrefabUtility.IsPartOfPrefabInstance(go)) return null;
        return PrefabUtility.GetOutermostPrefabInstanceRoot(go);
    }

    // Call after the rest pose has been put back, so the restored values and the
    // restored override list agree.
    public void End()
    {
        if (ended || instanceRoot == null) return;
        ended = true;

        var copy = new PropertyModification[baseline.Length];
        System.Array.Copy(baseline, copy, baseline.Length);
        PrefabUtility.SetPropertyModifications(instanceRoot, copy);
    }

    // Removes overrides that only change a bone's local rotation, and leaves
    // everything else alone - including the instance root's own rotation, which
    // is how the avatar is placed in the scene. Used to clean up after the
    // earlier tool runs; kept because it is also the safest way to clear residue.
    public static int StripBoneRotations(GameObject root)
    {
        var instanceRoot = ResolveRoot(root);
        if (instanceRoot == null) return 0;

        var current = PrefabUtility.GetPropertyModifications(instanceRoot);
        if (current == null || current.Length == 0) return 0;

        var keep = Filter(current, instanceRoot, out var dropped);
        if (dropped > 0) PrefabUtility.SetPropertyModifications(instanceRoot, keep);
        return dropped;
    }

    // A modification's target may be either the scene object or the object in
    // the prefab asset, so the instance root is matched against both. Entries for
    // added components have no target at all and are always kept.
    static PropertyModification[] Filter(PropertyModification[] mods, GameObject instanceRoot, out int dropped)
    {
        var rootTransform = instanceRoot.transform;
        var rootSource = PrefabUtility.GetCorrespondingObjectFromSource(rootTransform);

        var keep = new List<PropertyModification>(mods.Length);
        dropped = 0;
        foreach (var mod in mods)
        {
            var transform = mod.target as Transform;
            var isBoneRotation = transform != null
                              && transform != rootTransform
                              && transform != rootSource
                              && mod.propertyPath != null
                              && mod.propertyPath.StartsWith("m_LocalRotation.");
            if (isBoneRotation) dropped++;
            else keep.Add(mod);
        }

        return keep.ToArray();
    }
}
