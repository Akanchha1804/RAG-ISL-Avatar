// One-shot rig audit. Runs only when a request flag exists, writes a report,
// and never modifies the scene. Delete this file once the audit phase is over.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEngine;
using UniHumanoid;
using UniVRM10;

public static class RigAudit
{
    const string RequestPath = @"C:\Users\user\AppData\Local\Temp\opencode\rig-audit.request";
    const string OutPath = @"C:\Users\user\AppData\Local\Temp\opencode\rig-audit.txt";

    [InitializeOnLoadMethod]
    static void Boot()
    {
        if (!File.Exists(RequestPath)) return;
        File.Delete(RequestPath);
        EditorApplication.delayCall += Run;
    }

    static readonly string[] Joints =
    {
        "ThumbProximal", "ThumbIntermediate", "ThumbDistal",
        "IndexProximal", "IndexIntermediate", "IndexDistal",
        "MiddleProximal", "MiddleIntermediate", "MiddleDistal",
        "RingProximal", "RingIntermediate", "RingDistal",
        "LittleProximal", "LittleIntermediate", "LittleDistal",
    };

    class BoneW
    {
        public int Verts;
        public float Sum;
        public float Max;
    }

    static void Run()
    {
        var sb = new StringBuilder();
        try
        {
            var inst = UnityEngine.Object.FindObjectsByType<Vrm10Instance>(FindObjectsSortMode.None).FirstOrDefault();
            if (inst == null)
            {
                File.WriteAllText(OutPath, "NO Vrm10Instance IN OPEN SCENE");
                return;
            }

            var root = inst.transform;
            var animator = inst.GetComponent<Animator>();
            var humanoid = inst.Humanoid;
            var weights = CollectWeights(root);
            var all = root.GetComponentsInChildren<Transform>(true);
            var smrs = root.GetComponentsInChildren<SkinnedMeshRenderer>(true);

            sb.AppendLine("# RIG AUDIT");
            sb.AppendLine("root: " + Path(root));
            sb.AppendLine("scene: " + UnityEngine.SceneManagement.SceneManager.GetActiveScene().path);
            sb.AppendLine("animator: " + (animator ? animator.name : "<none>"));
            sb.AppendLine("animator.isHuman: " + (animator != null && animator.isHuman));
            sb.AppendLine("avatar valid: " + (animator && animator.avatar ? animator.avatar.isValid.ToString() : "n/a"));
            sb.AppendLine("transforms: " + all.Length);
            sb.AppendLine("skinned renderers: " + smrs.Length + " (" + string.Join(", ", smrs.Select(s => s.name)) + ")");
            sb.AppendLine("vertices: " + smrs.Sum(s => s.sharedMesh ? s.sharedMesh.vertexCount : 0));
            sb.AppendLine();

            // duplicate role mapping check
            var mapped = new List<(string role, Transform t)>();
            foreach (var side in new[] { "Left", "Right" })
            {
                foreach (var j in Joints)
                {
                    var t = Get(humanoid, side + j);
                    if (t) mapped.Add((side + j, t));
                }
            }
            var dupes = mapped.GroupBy(m => m.t).Where(g => g.Count() > 1)
                .Select(g => g.Key.name + " <- " + string.Join(", ", g.Select(x => x.role)))
                .ToList();
            sb.AppendLine("finger roles mapped: " + mapped.Count + "/30");
            sb.AppendLine("duplicate mappings: " + (dupes.Count == 0 ? "none" : string.Join("; ", dupes)));
            sb.AppendLine();

            sb.AppendLine("## FINGERS");
            sb.AppendLine("side | joint | transform | path | localPos (x,y,z) | localEuler (x,y,z) | scale | child | skinVerts | weightSum | weightMax | mirrorDeltaDeg | flags");
            foreach (var side in new[] { "Left", "Right" })
            {
                foreach (var j in Joints)
                {
                    var t = Get(humanoid, side + j);
                    var flags = new List<string>();
                    if (!t)
                    {
                        sb.AppendLine(side + " | " + j + " | <UNMAPPED>");
                        continue;
                    }
                    var p = t.localPosition;
                    var e = t.localRotation.eulerAngles;
                    var s = t.localScale;
                    if (float.IsNaN(p.x + p.y + p.z) || float.IsNaN(e.x + e.y + e.z)) flags.Add("NaN");
                    if ((s - Vector3.one).sqrMagnitude > 1e-6f) flags.Add("scale");
                    if (p.magnitude < 1e-5f) flags.Add("zero-length");
                    if (!weights.TryGetValue(t, out var w) || w.Verts == 0) flags.Add("no-skin");
                    else if (w.Max < 0.05f) flags.Add("weak-skin");

                    // mirror comparison against the opposite hand
                    var other = Get(humanoid, (side == "Left" ? "Right" : "Left") + j);
                    string mirror = "";
                    if (other)
                    {
                        var mirrored = new Quaternion(t.localRotation.x, -t.localRotation.y, -t.localRotation.z, t.localRotation.w);
                        var d = Quaternion.Angle(other.localRotation, mirrored);
                        mirror = d.ToString("0.0", CultureInfo.InvariantCulture);
                        if (d > 5f) flags.Add("mirror");
                    }

                    var child = t.childCount > 0 ? t.GetChild(0) : null;
                    sb.AppendLine(string.Join(" | ", new[]
                    {
                        side, j, t.name, Path(t),
                        F(p), F(e), F(s),
                        child ? child.name + " (" + child.localPosition.magnitude.ToString("0.0000", CultureInfo.InvariantCulture) + ")" : "<leaf>",
                        w != null ? w.Verts.ToString() : "0",
                        w != null ? w.Sum.ToString("0.00", CultureInfo.InvariantCulture) : "0",
                        w != null ? w.Max.ToString("0.00", CultureInfo.InvariantCulture) : "0",
                        mirror,
                        flags.Count == 0 ? "ok" : string.Join(",", flags),
                    }));
                }
                sb.AppendLine();
            }

            sb.AppendLine("## HAND / ARM CHAIN");
            foreach (var side in new[] { "Left", "Right" })
            {
                foreach (var j in new[] { "Shoulder", "UpperArm", "LowerArm", "Hand" })
                {
                    var t = Get(humanoid, side + j);
                    if (!t) { sb.AppendLine(side + j + ": UNMAPPED"); continue; }
                    weights.TryGetValue(t, out var w);
                    sb.AppendLine(string.Join(" | ", new[]
                    {
                        side + j, t.name, Path(t), F(t.localPosition), F(t.localRotation.eulerAngles),
                        t.childCount.ToString(),
                        w != null ? w.Verts.ToString() : "0",
                        w != null ? w.Sum.ToString("0.00", CultureInfo.InvariantCulture) : "0",
                    }));
                }
            }
            sb.AppendLine();

            sb.AppendLine("## FULL SKELETON (name | path | localPos | localEuler | scale | skinVerts | weightMax)");
            foreach (var t in all.OrderBy(t => Path(t)))
            {
                weights.TryGetValue(t, out var w);
                sb.AppendLine(string.Join(" | ", new[]
                {
                    t.name, Path(t), F(t.localPosition), F(t.localRotation.eulerAngles), F(t.localScale),
                    w != null ? w.Verts.ToString() : "0",
                    w != null ? w.Max.ToString("0.00", CultureInfo.InvariantCulture) : "0",
                }));
            }

            File.WriteAllText(OutPath, sb.ToString(), new UTF8Encoding(false));
        }
        catch (Exception ex)
        {
            File.WriteAllText(OutPath, "AUDIT FAILED\n" + ex, new UTF8Encoding(false));
        }
    }

    static string F(Vector3 v)
    {
        return v.x.ToString("0.####", CultureInfo.InvariantCulture) + "," +
               v.y.ToString("0.####", CultureInfo.InvariantCulture) + "," +
               v.z.ToString("0.####", CultureInfo.InvariantCulture);
    }

    static string Path(Transform t)
    {
        var stack = new Stack<string>();
        while (t) { stack.Push(t.name); t = t.parent; }
        return string.Join("/", stack);
    }

    static Transform Get(UniHumanoid.Humanoid h, string role)
    {
        if (h == null) return null;
        if (!Enum.TryParse<HumanBodyBones>(role, out var bone)) return null;
        return h.GetBoneTransform(bone);
    }

    static Dictionary<Transform, BoneW> CollectWeights(Transform root)
    {
        var map = new Dictionary<Transform, BoneW>();
        foreach (var smr in root.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            var mesh = smr.sharedMesh;
            var bones = smr.bones;
            if (!mesh || bones == null || bones.Length == 0) continue;
            var bw = mesh.boneWeights;
            if (bw == null || bw.Length == 0) continue;
            for (var v = 0; v < bw.Length; v++)
            {
                var b = bw[v];
                Acc(map, bones, b.boneIndex0, b.weight0);
                Acc(map, bones, b.boneIndex1, b.weight1);
                Acc(map, bones, b.boneIndex2, b.weight2);
                Acc(map, bones, b.boneIndex3, b.weight3);
            }
        }
        return map;
    }

    static void Acc(Dictionary<Transform, BoneW> map, Transform[] bones, int index, float weight)
    {
        if (weight <= 0.0001f) return;
        if (index < 0 || index >= bones.Length) return;
        var t = bones[index];
        if (!t) return;
        if (!map.TryGetValue(t, out var s)) { s = new BoneW(); map[t] = s; }
        s.Verts++;
        s.Sum += weight;
        if (weight > s.Max) s.Max = weight;
    }
}
