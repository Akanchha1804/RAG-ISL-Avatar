// Diagnostic: dumps, per frame, where the retargeter actually put each arm in
// Unity world space next to where the signer's pose says it should be.
//
// This answers one question that the browser replay cannot: is the arm wrong in
// Unity (a retarget bug) or only after the bake is replayed in three.js (a
// coordinate-conversion bug)? Runs headless:
//
//   Unity.exe -batchmode -quit -nographics -projectPath "ISL-3D Avatar" \
//             -executeMethod ArmProbe.Dump
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;
using UniVRM10;

public static class ArmProbe
{
    const string Out =
        "C:/Users/user/AppData/Local/Temp/opencode/arm_probe.json";

    [MenuItem("Tools/ISL/Probe Arm Placement")]
    public static void Dump()
    {
        var root = Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));
        var asset = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/model_isl.vrm");
        if (!asset)
        {
            Debug.LogError("[ArmProbe] Assets/model_isl.vrm not found");
            return;
        }

        var go = Object.Instantiate(asset);
        var instance = go.GetComponent<Vrm10Instance>() ?? go.GetComponentInChildren<Vrm10Instance>();
        if (!instance)
        {
            Debug.LogError("[ArmProbe] no Vrm10Instance");
            return;
        }
        var animator = instance.GetComponent<Animator>();
        if (animator) animator.enabled = false;

        var clips = new[]
        {
            "help_me_landmarks.json",
            "congratulations_landmarks.json",
            "i_am_hungry_landmarks.json",
        };

        var sb = new StringBuilder();
        sb.Append("[");
        var first = true;

        foreach (var name in clips)
        {
            var path = Path.Combine(root, "ISL_MediaPipe/output_landmarks_pose", name);
            if (!File.Exists(path))
            {
                Debug.LogWarning("[ArmProbe] missing " + path);
                continue;
            }
            string err;
            var clip = SignClip.Load(path, out err);
            if (clip == null)
            {
                Debug.LogWarning("[ArmProbe] " + name + ": " + err);
                continue;
            }

            var rig = new SignRig(instance);
            rig.Calibrate(clip);
            var space = rig.Space;

            if (!first) sb.Append(",");
            first = false;
            sb.Append("{\"clip\":").Append(J(Path.GetFileNameWithoutExtension(name)));
            sb.Append(",\"frameCount\":").Append(clip.frames.Length);
            sb.Append(",\"fps\":").Append(F(clip.fps));
            sb.Append(",\"space\":{");
            sb.Append("\"origin\":").Append(V(space.origin));
            sb.Append(",\"right\":").Append(V(space.right));
            sb.Append(",\"up\":").Append(V(space.up));
            sb.Append(",\"forward\":").Append(V(space.forward));
            sb.Append(",\"forwardOffset\":").Append(F(space.forwardOffset));
            sb.Append(",\"metresPerPixel\":").Append(F(space.metresPerPixel));
            sb.Append(",\"bodyMetresPerPixel\":").Append(F(space.bodyMetresPerPixel));
            sb.Append(",\"centrePx\":[").Append(F(space.centrePx.x)).Append(",")
              .Append(F(space.centrePx.y)).Append("]");
            sb.Append(",\"reachScale\":").Append(F(space.reachScale));
            sb.Append(",\"avatarShoulderSpacing\":").Append(F(space.avatarShoulderSpacing));
            sb.Append(",\"avatarReach\":").Append(F(space.avatarReach));
            sb.Append("},\"rest\":{");
            sb.Append("\"upperArmL\":").Append(V(rig.Left.UpperArm.position));
            sb.Append(",\"lowerArmL\":").Append(V(rig.Left.LowerArm.position));
            sb.Append(",\"handL\":").Append(V(rig.Left.Hand.position));
            sb.Append(",\"upperArmR\":").Append(V(rig.Right.UpperArm.position));
            sb.Append(",\"lowerArmR\":").Append(V(rig.Right.LowerArm.position));
            sb.Append(",\"handR\":").Append(V(rig.Right.Hand.position));
            sb.Append(",\"restRotL\":").Append(Q(rig.Left.Hand.localRotation));
            sb.Append("},\"restLocal\":{");
            sb.Append("\"LeftUpperArm\":").Append(Q(rig.Left.UpperArm.localRotation));
            sb.Append(",\"LeftLowerArm\":").Append(Q(rig.Left.LowerArm.localRotation));
            sb.Append(",\"LeftHand\":").Append(Q(rig.Left.Hand.localRotation));
            sb.Append(",\"RightUpperArm\":").Append(Q(rig.Right.UpperArm.localRotation));
            sb.Append(",\"RightLowerArm\":").Append(Q(rig.Right.LowerArm.localRotation));
            sb.Append(",\"RightHand\":").Append(Q(rig.Right.Hand.localRotation));
            for (var c = 0; c < 5; c++)
            {
                var chains = new[] { rig.Left.Thumb, rig.Left.Index, rig.Left.Middle,
                                     rig.Left.Ring, rig.Left.Little };
                var names = new[] { "Thumb", "Index", "Middle", "Ring", "Little" };
                var chain = chains[c];
                if (chain == null) continue;
                for (var j = 0; j < chain.Length; j++)
                {
                    if (!chain[j]) continue;
                    sb.Append(",\"Left").Append(names[c]).Append(j + 1).Append("\":")
                      .Append(Q(chain[j].localRotation));
                }
                var rchain = new[] { rig.Right.Thumb, rig.Right.Index, rig.Right.Middle,
                                     rig.Right.Ring, rig.Right.Little }[c];
                if (rchain == null) continue;
                for (var j = 0; j < rchain.Length; j++)
                {
                    if (!rchain[j]) continue;
                    sb.Append(",\"Right").Append(names[c]).Append(j + 1).Append("\":")
                      .Append(Q(rchain[j].localRotation));
                }
            }
            sb.Append("},\"restLocalPos\":{");
            sb.Append("\"LeftUpperArm\":").Append(V(rig.Left.UpperArm.localPosition));
            sb.Append(",\"LeftLowerArm\":").Append(V(rig.Left.LowerArm.localPosition));
            sb.Append(",\"LeftHand\":").Append(V(rig.Left.Hand.localPosition));
            sb.Append(",\"RightLowerArm\":").Append(V(rig.Right.LowerArm.localPosition));
            sb.Append(",\"RightHand\":").Append(V(rig.Right.Hand.localPosition));
            sb.Append("},\"frames\":[");

            for (var i = 0; i < clip.frames.Length; i++)
            {
                if (i > 0) sb.Append(",");
                var frame = clip.frames[i];
                rig.Apply(frame, clip);

                sb.Append("{\"i\":").Append(i);
                sb.Append(",\"avatar\":{");
                sb.Append("\"L\":").Append(Chain(rig.Left));
                sb.Append(",\"R\":").Append(Chain(rig.Right));
                sb.Append("},\"signer\":{");
                sb.Append("\"L\":").Append(Signer(rig, frame.pose, true));
                sb.Append(",\"R\":").Append(Signer(rig, frame.pose, false));
                sb.Append("},\"baked\":{");
                sb.Append("\"L\":").Append(Baked(rig.Left, "Left"));
                sb.Append(",\"R\":").Append(Baked(rig.Right, "Right"));
                sb.Append("},\"joints\":{");
                sb.Append("\"L\":").Append(HandJoints(rig.Left));
                sb.Append(",\"R\":").Append(HandJoints(rig.Right));
                sb.Append("}}");
            }

            sb.Append("]}");
            rig.RestoreRest();
            Debug.Log("[ArmProbe] dumped " + name + " (" + clip.frames.Length + " frames)");
        }

        sb.Append("]");
        File.WriteAllText(Out, sb.ToString());
        Debug.Log("[ArmProbe] wrote " + Out);

        Object.DestroyImmediate(go);
    }

    static string Chain(HandRig r)
    {
        if (r == null || !r.UpperArm) return "null";
        return "{\"shoulder\":" + V(r.UpperArm.position)
             + ",\"elbow\":" + V(r.LowerArm.position)
             + ",\"wrist\":" + V(r.Hand.position) + "}";
    }

    static string HandJoints(HandRig r)
    {
        if (r == null || !r.Hand) return "null";
        var sb = new StringBuilder("{");
        sb.Append("\"wrist\":").Append(V(r.Hand.position));
        var names = new[] { "Thumb", "Index", "Middle", "Ring", "Little" };
        var chains = new[] { r.Thumb, r.Index, r.Middle, r.Ring, r.Little };
        for (var c = 0; c < 5; c++)
        {
            sb.Append(",\"").Append(names[c]).Append("\":[");
            var chain = chains[c];
            var first = true;
            if (chain != null)
            {
                for (var j = 0; j < chain.Length; j++)
                {
                    if (!chain[j]) continue;
                    if (!first) sb.Append(",");
                    first = false;
                    sb.Append(V(chain[j].position));
                }
            }
            sb.Append("]");
        }
        sb.Append("}");
        return sb.ToString();
    }

    static string Signer(SignRig rig, PoseFrameData pose, bool left)
    {
        if (pose == null) return "null";
        Vector3 s, e, w;
        if (!rig.SignerArm(pose, left, out s, out e, out w)) return "null";
        // Unity-mapped: Space.Direction converts the raw (x right, y down,
        // z away) pose vector into avatar space.
        return "{\"shoulder\":" + V(rig.Space.Direction(s))
             + ",\"elbow\":" + V(rig.Space.Direction(e))
             + ",\"wrist\":" + V(rig.Space.Direction(w))
             + ",\"rawWrist\":" + V(w) + "}";
    }

    static string Baked(HandRig r, string side)
    {
        if (r == null || !r.UpperArm) return "null";
        var sb = new StringBuilder("{");
        sb.Append("\"UpperArm\":").Append(Q(r.UpperArm.localRotation));
        sb.Append(",\"LowerArm\":").Append(Q(r.LowerArm.localRotation));
        sb.Append(",\"Hand\":").Append(Q(r.Hand.localRotation));
        var names = new[] { "Thumb", "Index", "Middle", "Ring", "Little" };
        var chains = new[] { r.Thumb, r.Index, r.Middle, r.Ring, r.Little };
        for (var c = 0; c < 5; c++)
        {
            var chain = chains[c];
            if (chain == null) continue;
            for (var j = 0; j < chain.Length; j++)
            {
                if (!chain[j]) continue;
                sb.Append(",\"").Append(side).Append(names[c]).Append(j + 1).Append("\":")
                  .Append(Q(chain[j].localRotation));
            }
        }
        sb.Append("}");
        return sb.ToString();
    }

    static string V(Vector3 v)
    {
        return "[" + F(v.x) + "," + F(v.y) + "," + F(v.z) + "]";
    }

    static string Q(Quaternion q)
    {
        return "[" + F(q.x) + "," + F(q.y) + "," + F(q.z) + "," + F(q.w) + "]";
    }

    static string F(float f)
    {
        return f.ToString("0.######", CultureInfo.InvariantCulture);
    }

    static string J(string s)
    {
        return "\"" + s.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";
    }
}
