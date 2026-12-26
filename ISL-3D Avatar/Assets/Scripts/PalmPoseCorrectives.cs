using System.Collections.Generic;
using UnityEngine;

// Generic, bounded wrist/palm pose-space corrections. Does not change any bones
// or baked animation. All shapes are optional; no per-frame allocations.
public sealed class PalmPoseCorrectives
{
    sealed class Entry
    {
        public SkinnedMeshRenderer Renderer;
        public HandRig Rig;
        public Quaternion[] Anchor, Neutral;
        public int Index;
        public float Raw, Support, Gate, Last = -1;
    }
    readonly List<Entry> entries = new List<Entry>(12);
    public int Count => entries.Count;
    public PalmPoseCorrectives(Transform root, SignRig rig)
    {
        if (!root || rig == null) return;
        foreach (var renderer in root.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            if (!renderer.sharedMesh) continue;
            Add(renderer, rig.Right, "PalmRepair_R_00", new Quaternion[] { new Quaternion(0.846280634f, 0.398325056f, 0.320572168f, -0.149598852f).normalized, new Quaternion(0.642968416f, 0.356843323f, -0.067493938f, 0.674313724f).normalized, new Quaternion(-0.006826403f, 0.139747694f, -0.057762057f, 0.988477409f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, -0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, -0.246799260f, 0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, 0.009704283f, 0.000000025f, 0.999952912f).normalized });
            Add(renderer, rig.Right, "PalmRepair_R_01", new Quaternion[] { new Quaternion(0.936816692f, -0.318396211f, -0.143461347f, -0.020426504f).normalized, new Quaternion(0.563032985f, 0.409505069f, 0.145309001f, 0.702982724f).normalized, new Quaternion(-0.051631499f, 0.166877195f, -0.289646804f, 0.941058397f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, -0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, -0.246799260f, 0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, 0.009704283f, 0.000000025f, 0.999952912f).normalized });
            Add(renderer, rig.Right, "PalmRepair_R_02", new Quaternion[] { new Quaternion(-0.366367251f, -0.316103309f, -0.676568687f, 0.555075347f).normalized, new Quaternion(0.633306801f, 0.367570132f, -0.040615503f, 0.679827273f).normalized, new Quaternion(0.006664589f, -0.013983615f, -0.357442319f, 0.933806777f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, -0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, -0.246799260f, 0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, 0.009704283f, 0.000000025f, 0.999952912f).normalized });
            Add(renderer, rig.Right, "PalmRepair_R_03", new Quaternion[] { new Quaternion(0.814431429f, 0.564267516f, -0.098096967f, 0.093169846f).normalized, new Quaternion(0.655376136f, 0.340322524f, -0.100620903f, 0.666737020f).normalized, new Quaternion(-0.110439956f, 0.135694176f, -0.619554043f, 0.765207767f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, -0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, -0.246799260f, 0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, 0.009704283f, 0.000000025f, 0.999952912f).normalized });
            Add(renderer, rig.Right, "PalmRepair_R_04", new Quaternion[] { new Quaternion(0.570742846f, -0.284430414f, 0.057702865f, 0.768129170f).normalized, new Quaternion(0.640628278f, 0.322828889f, 0.029689644f, 0.696057022f).normalized, new Quaternion(-0.035973776f, 0.170896992f, -0.201809391f, 0.963728786f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, -0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, -0.246799260f, 0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, 0.009704283f, 0.000000025f, 0.999952912f).normalized });
            Add(renderer, rig.Right, "PalmRepair_R_05", new Quaternion[] { new Quaternion(-0.985033691f, -0.066529147f, -0.158999979f, -0.001239166f).normalized, new Quaternion(0.636608899f, 0.335920006f, 0.020406982f, 0.693880677f).normalized, new Quaternion(-0.109110937f, 0.136753872f, -0.612099707f, 0.771185577f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, -0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, -0.246799260f, 0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, 0.009704283f, 0.000000025f, 0.999952912f).normalized });
            Add(renderer, rig.Left, "PalmRepair_L_00", new Quaternion[] { new Quaternion(-0.775218725f, 0.289214581f, 0.337986499f, 0.448504269f).normalized, new Quaternion(0.652658403f, -0.343495578f, 0.090847500f, 0.669174552f).normalized, new Quaternion(-0.010779950f, -0.101392001f, 0.093735762f, 0.990362108f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, 0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, 0.246799260f, -0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, -0.009704283f, -0.000000025f, 0.999952912f).normalized });
            Add(renderer, rig.Left, "PalmRepair_L_01", new Quaternion[] { new Quaternion(0.794259369f, 0.378093243f, 0.200270161f, 0.431380868f).normalized, new Quaternion(0.575135946f, -0.406169921f, -0.114354044f, 0.700833678f).normalized, new Quaternion(-0.057132639f, -0.165092960f, 0.320508152f, 0.930996656f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, 0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, 0.246799260f, -0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, -0.009704283f, -0.000000025f, 0.999952912f).normalized });
            Add(renderer, rig.Left, "PalmRepair_L_02", new Quaternion[] { new Quaternion(0.961302519f, -0.261861295f, 0.077027135f, -0.037322037f).normalized, new Quaternion(0.556474805f, -0.410809338f, -0.161777020f, 0.703846335f).normalized, new Quaternion(-0.045978501f, -0.168505892f, 0.257932544f, 0.950243413f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, 0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, 0.246799260f, -0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, -0.009704283f, -0.000000025f, 0.999952912f).normalized });
            Add(renderer, rig.Left, "PalmRepair_L_03", new Quaternion[] { new Quaternion(0.764048219f, -0.422339797f, -0.462766767f, -0.153968886f).normalized, new Quaternion(0.570582509f, -0.377218664f, -0.173980311f, 0.708429694f).normalized, new Quaternion(0.070071042f, 0.087224849f, 0.625407159f, 0.772235632f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, 0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, 0.246799260f, -0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, -0.009704283f, -0.000000025f, 0.999952912f).normalized });
            Add(renderer, rig.Left, "PalmRepair_L_04", new Quaternion[] { new Quaternion(0.492464095f, -0.652545333f, -0.304422468f, -0.488866776f).normalized, new Quaternion(0.641488910f, -0.358631700f, 0.063516632f, 0.675160050f).normalized, new Quaternion(0.076408640f, 0.089269564f, 0.582497060f, 0.804294646f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, 0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, 0.246799260f, -0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, -0.009704283f, -0.000000025f, 0.999952912f).normalized });
            Add(renderer, rig.Left, "PalmRepair_L_05", new Quaternion[] { new Quaternion(0.973110497f, 0.222144693f, -0.060887575f, 0.000697959f).normalized, new Quaternion(0.610567093f, -0.382652164f, -0.032243695f, 0.692636609f).normalized, new Quaternion(-0.059786960f, -0.164160058f, 0.335397989f, 0.925734997f).normalized }, new Quaternion[] { new Quaternion(0.000000000f, -0.000000000f, 0.000000000f, 1.000000000f).normalized, new Quaternion(0.703165948f, 0.246799260f, -0.243979663f, 0.620581746f).normalized, new Quaternion(-0.000000014f, -0.009704283f, -0.000000025f, 0.999952912f).normalized });
        }
        if (entries.Count > 0) Debug.Log("[PalmPoseCorrectives] bound " + entries.Count + " skin shapes");
    }
    void Add(SkinnedMeshRenderer renderer, HandRig rig, string name, Quaternion[] anchor, Quaternion[] neutral)
    {
        if (rig == null || !rig.Hand || rig.Thumb == null || rig.Index == null || rig.Thumb.Length == 0 || rig.Index.Length == 0 || !rig.Thumb[0] || !rig.Index[0]) return;
        int ix = renderer.sharedMesh.GetBlendShapeIndex(name);
        if (ix < 0) return;
        entries.Add(new Entry { Renderer = renderer, Rig = rig, Index = ix, Anchor = anchor, Neutral = neutral });
    }
    static float Dist(HandRig rig, Quaternion[] target)
    {
        float a = Quaternion.Angle(rig.Hand.localRotation, target[0]);
        float b = Quaternion.Angle(rig.Thumb[0].localRotation, target[1]);
        float c = Quaternion.Angle(rig.Index[0].localRotation, target[2]);
        return Mathf.Sqrt(a*a + 0.32f*b*b + 0.22f*c*c);
    }
    static float Smooth(float x) { x = Mathf.Clamp01(x); return x*x*(3 - 2*x); }
    public void Apply()
    {
        float lsum = 0, rsum = 0, lmax = 0, rmax = 0;
        foreach (var entry in entries)
        {
            if (!entry.Renderer || !entry.Rig.Hand) { entry.Raw = 0; continue; }
            float d = Dist(entry.Rig, entry.Anchor);
            entry.Support = Smooth((75 - d)/50);
            entry.Raw = entry.Support / ((d+5)*(d+5));
            entry.Gate = Smooth((Dist(entry.Rig, entry.Neutral)-25)/35);
            if (entry.Rig.Left) { lsum += entry.Raw; lmax = Mathf.Max(lmax, entry.Support); }
            else { rsum += entry.Raw; rmax = Mathf.Max(rmax, entry.Support); }
        }
        foreach (var e in entries)
        {
            if (!e.Renderer) continue;
            float sum = e.Rig.Left ? lsum : rsum, max = e.Rig.Left ? lmax : rmax;
            float weight = sum > 1e-8f ? 100 * e.Gate * max * e.Raw / sum : 0;
            if (Mathf.Abs(weight - e.Last) < .05f) continue;
            e.Renderer.SetBlendShapeWeight(e.Index, weight); e.Last = weight;
        }
    }
}
