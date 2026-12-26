using System.Collections.Generic;
using UnityEngine;

// Pose-space wrist surface corrections. No bone rotation is modified.
// Corrections are selected solely by wrist orientation, not sign identity.
// Nearby anchors interpolate smoothly and never stack beyond 100%.
public sealed class WristPoseCorrectives
{
    sealed class Entry
    {
        public SkinnedMeshRenderer Renderer;
        public Transform Bone;
        public Quaternion Anchor;
        public int Index;
        public bool Left;
        public float Raw;
        public float Last = -1f;
    }

    readonly List<Entry> _entries = new List<Entry>(6);
    readonly PalmPoseCorrectives _palm;
    public int Count => _entries.Count + (_palm?.Count ?? 0);

    public WristPoseCorrectives(Transform root, SignRig rig)
    {
        if (!root || rig == null) return;
        foreach (var renderer in root.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            if (!renderer.sharedMesh) continue;
            Add(renderer, rig.Right?.Hand, "WristFill_R_A", false,
                new Quaternion(0.6818439f, 0.3264794f, 0.1427755f, -0.6388391f));
            Add(renderer, rig.Left?.Hand, "WristFill_L_A", true,
                new Quaternion(0.6818439f, -0.3264794f, -0.1427755f, -0.6388391f));
            Add(renderer, rig.Right?.Hand, "WristFill_R_B", false,
                new Quaternion(0.7508472f, -0.2347237f, 0.2569459f, 0.5613486f));
            Add(renderer, rig.Left?.Hand, "WristFill_L_B", true,
                new Quaternion(0.7508472f, 0.2347237f, -0.2569459f, 0.5613486f));
            Add(renderer, rig.Right?.Hand, "WristFill_R_C", false,
                new Quaternion(0.6143188f, 0.4387468f, 0.2885216f, -0.5889559f));
            Add(renderer, rig.Left?.Hand, "WristFill_L_C", true,
                new Quaternion(0.6143188f, -0.4387468f, -0.2885216f, -0.5889559f));
        }
        _palm = new PalmPoseCorrectives(root, rig);
        if (_entries.Count > 0) Debug.Log("[WristPoseCorrectives] bound " + _entries.Count + " skin shapes");
    }

    void Add(SkinnedMeshRenderer renderer, Transform bone, string name, bool left, Quaternion anchor)
    {
        if (!bone) return;
        int index = renderer.sharedMesh.GetBlendShapeIndex(name);
        if (index < 0) return;
        _entries.Add(new Entry { Renderer = renderer, Bone = bone, Anchor = anchor.normalized, Index = index, Left = left });
    }

    static float Smooth(float t)
    {
        t = Mathf.Clamp01(t);
        return t * t * (3f - 2f * t);
    }

    public void Apply()
    {
        _palm?.Apply();
        float leftMin = 180f, rightMin = 180f, leftSum = 0f, rightSum = 0f;
        foreach (var entry in _entries)
        {
            if (!entry.Bone || !entry.Renderer) { entry.Raw = 0f; continue; }
            float d = Quaternion.Angle(entry.Bone.localRotation, entry.Anchor);
            float support = Smooth((45f - d) / 33f);
            entry.Raw = support / ((d + 2f) * (d + 2f));
            if (entry.Left) { leftMin = Mathf.Min(leftMin, d); leftSum += entry.Raw; }
            else { rightMin = Mathf.Min(rightMin, d); rightSum += entry.Raw; }
        }
        float leftAmount = Smooth((45f - leftMin) / 33f);
        float rightAmount = Smooth((45f - rightMin) / 33f);
        foreach (var entry in _entries)
        {
            if (!entry.Renderer) continue;
            float sum = entry.Left ? leftSum : rightSum;
            float amount = entry.Left ? leftAmount : rightAmount;
            float weight = sum > 1e-8f ? 100f * amount * entry.Raw / sum : 0f;
            if (Mathf.Abs(entry.Last - weight) < 0.05f) continue;
            entry.Renderer.SetBlendShapeWeight(entry.Index, weight);
            entry.Last = weight;
        }
    }
}

