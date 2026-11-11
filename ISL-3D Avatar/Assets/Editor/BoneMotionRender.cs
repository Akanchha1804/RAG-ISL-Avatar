// Offscreen render pass for the finger bones. For every finger joint it finds
// the local axis + sign that curls the finger toward the palm, then renders the
// joint at rest / half / full bend from two camera angles.
//
// Skinned meshes are only re-skinned once per editor frame, so each render is
// spread over a frame: pose on one tick, capture on the next.
//
// Read-only: every rest rotation and light intensity is restored, nothing is saved.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEditorInternal;
using UnityEngine;
using UniVRM10;

public static class BoneMotionRender
{
    const string Flag = @"C:\Users\user\AppData\Local\Temp\opencode\bone-render.request";
    const string OutDir = @"C:\Users\user\AppData\Local\Temp\opencode\bone-shots";
    const int Size = 320;
    const float LightScale = 0.35f;

    [InitializeOnLoadMethod]
    static void Boot()
    {
        if (!File.Exists(Flag)) return;
        File.Delete(Flag);
        EditorApplication.delayCall += Start;
    }

    struct Target
    {
        public string Side;
        public string Label;
        public Transform Bone;
        public Transform Hand;
    }

    class Shot
    {
        public Transform Bone;
        public Quaternion Local;
        public Vector3 CamPos;
        public Quaternion CamRot;
        public float OrthoSize;
        public string File;
        public int TaskIndex;
    }

    static readonly List<Shot> shots = new List<Shot>();
    static readonly List<string> rows = new List<string>();
    static readonly List<Target> done = new List<Target>();
    static readonly Dictionary<string, Vector3> poseLocal = new Dictionary<string, Vector3>();
    static readonly Dictionary<string, Vector3> worldAxes = new Dictionary<string, Vector3>();
    static readonly Dictionary<Transform, Quaternion> rest = new Dictionary<Transform, Quaternion>();
    static readonly Dictionary<Light, float> lightRest = new Dictionary<Light, float>();

    static GameObject camGo;
    static Camera cam;
    static RenderTexture rt;
    static Texture2D tex;
    static string outDir;
    static int index;
    static int totalBones;
    static StringBuilder log = new StringBuilder();
    static bool running;

    static void Start()
    {
        if (running) return;
        try
        {
            var inst = UnityEngine.Object.FindObjectsByType<Vrm10Instance>(FindObjectsSortMode.None).FirstOrDefault();
            if (inst == null) { FinishWith("NO Vrm10Instance"); return; }
            var hum = inst.Humanoid;
            if (hum == null) { FinishWith("NO Humanoid"); return; }

            outDir = OutDir;
            Directory.CreateDirectory(outDir);
            foreach (var f in Directory.GetFiles(outDir, "*.png")) File.Delete(f);

            var targets = new List<Target>();
            foreach (var side in new[] { "Left", "Right" })
            {
                var hand = hum.GetBoneTransform(side == "Left" ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand);
                void Add(string label, string role)
                {
                    var t = hum.GetBoneTransform((HumanBodyBones)Enum.Parse(typeof(HumanBodyBones), side + role, true));
                    if (t && hand) targets.Add(new Target { Side = side, Label = label, Bone = t, Hand = hand });
                }
                Add("thumb metacarpal", "ThumbProximal");
                Add("thumb proximal", "ThumbIntermediate");
                Add("thumb distal", "ThumbDistal");
                Add("index proximal", "IndexProximal");
                Add("index intermediate", "IndexIntermediate");
                Add("index distal", "IndexDistal");
                Add("middle proximal", "MiddleProximal");
                Add("middle intermediate", "MiddleIntermediate");
                Add("middle distal", "MiddleDistal");
                Add("ring proximal", "RingProximal");
                Add("ring intermediate", "RingIntermediate");
                Add("ring distal", "RingDistal");
                Add("little proximal", "LittleProximal");
                Add("little intermediate", "LittleIntermediate");
                Add("little distal", "LittleDistal");
            }
            totalBones = targets.Count;

            foreach (var t in inst.GetComponentsInChildren<Transform>(true)) rest[t] = t.localRotation;
            foreach (var l in UnityEngine.Object.FindObjectsByType<Light>(FindObjectsSortMode.None)) lightRest[l] = l.intensity;

            camGo = new GameObject("__BoneShotCam") { hideFlags = HideFlags.HideAndDontSave };
            cam = camGo.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.09f, 0.10f, 0.12f, 1f);
            cam.orthographic = true;
            cam.nearClipPlane = 0.005f;
            cam.farClipPlane = 50f;
            cam.allowHDR = false;
            cam.enabled = false;
            rt = new RenderTexture(Size, Size, 24, RenderTextureFormat.ARGB32) { antiAliasing = 4 };
            rt.Create();
            cam.targetTexture = rt;
            tex = new Texture2D(Size, Size, TextureFormat.RGB24, false);

            foreach (var kv in lightRest) if (kv.Key) kv.Key.intensity = kv.Value * LightScale;

            var outRows = new List<string> { "side|label|transform|axis|sign|axisName|score" };

            foreach (var tgt in targets)
            {
                var bone = tgt.Bone;
                var hand = tgt.Hand;

                var indexBase = Descend(hand, "Index1") ?? bone;
                var littleBase = Descend(hand, "Little1") ?? bone;
                var fingerDir = (indexBase.position - hand.position).normalized;
                var knuckle = (littleBase.position - indexBase.position).normalized;
                if (knuckle.sqrMagnitude < 0.5f) knuckle = hand.right;
                var palmNormal = Vector3.Cross(fingerDir, knuckle).normalized;
                if (palmNormal.sqrMagnitude < 0.5f) palmNormal = hand.forward;

                var knuckleCentre = (indexBase.position + littleBase.position) * 0.5f;
                var palmTarget = Vector3.Lerp(hand.position, knuckleCentre, 0.5f);

                var probe = SetupTip(bone, out var tip);
                var tipRest = tip.position;
                var thumbTip = Descend(hand, "Thumb3") ?? littleBase;

                // Flexion rotates about the knuckle line; the sign is chosen so the
                // tip swings toward the thumb side of the palm.
                var palmSide = Vector3.Dot(thumbTip.position - palmTarget, palmNormal) >= 0f ? 1f : -1f;
                var palmPoint = palmTarget + palmNormal * palmSide * 0.015f;
                var best = knuckle.normalized;
                var bestSign = 1;
                var bestScore = float.NegativeInfinity;
                foreach (var s in new[] { 1, -1 })
                {
                    bone.localRotation = rest[bone] * Quaternion.AngleAxis(45f * s, bone.InverseTransformDirection(best));
                    var moved = tip.position - tipRest;
                    bone.localRotation = rest[bone];
                    if (moved.magnitude < 1e-6f) continue;
                    var towardPalm = (palmPoint - tipRest).normalized;
                    var score = Vector3.Dot(moved.normalized, towardPalm);
                    if (score > bestScore) { bestScore = score; bestSign = s; }
                }
                best = bone.InverseTransformDirection(best).normalized;

                var tipRestPos = tipRest;

                // Frame this finger: centred between the joint and its tip.
                var reach = Mathf.Max(Vector3.Distance(bone.position, tipRestPos), 0.02f);
                var centre = (bone.position + tipRestPos) * 0.5f;
                var ortho = reach * 2.4f;

                // Look straight down the rotation axis: the bend is then a pure arc
                // in the image plane instead of moving toward the camera.
                var worldAxis = (bone.rotation * best).normalized;
                var views = new[]
                {
                    worldAxis,
                    (palmNormal + knuckle * 0.2f).normalized,
                };

                // Diagnose: how far does the tip actually travel, and how much of
                // that travel lands in the image plane?
                {
                    var camRot = Quaternion.LookRotation(-views[0], Vector3.up);
                    bone.localRotation = rest[bone] * Quaternion.AngleAxis(90f * bestSign, best);
                    var moved = tip.position - tipRestPos;
                    var screen = new Vector2(Vector3.Dot(moved, camRot * Vector3.right), Vector3.Dot(moved, camRot * Vector3.up)).magnitude;
                    log.AppendLine("   tip travel " + (moved.magnitude * 1000f).ToString("0", CultureInfo.InvariantCulture)
                        + " mm, on-screen " + (screen * 1000f).ToString("0", CultureInfo.InvariantCulture) + " mm");
                    bone.localRotation = rest[bone];
                }
                if (probe) UnityEngine.Object.DestroyImmediate(probe.gameObject);

                foreach (var angle in new[] { 0f, 45f, 90f })
                {
                    for (var v = 0; v < views.Length; v++)
                    {
                        var dir = views[v];
                        var up = Vector3.Cross(dir, Vector3.Cross(Vector3.up, dir)).normalized;
                        if (up.sqrMagnitude < 0.5f) up = Vector3.up;
                        shots.Add(new Shot
                        {
                            Bone = bone,
                            Local = rest[bone] * Quaternion.AngleAxis(angle * bestSign, best),
                            CamPos = centre + dir * 0.8f,
                            CamRot = Quaternion.LookRotation(-dir, up),
                            OrthoSize = ortho,
                            File = string.Format(CultureInfo.InvariantCulture, "{0}_{1}_{2:000}_{3}.png",
                                tgt.Side, tgt.Label.Replace(' ', '_'), (int)angle, v),
                        });
                    }
                }

                outRows.Add(string.Join("|", new[]
                {
                    tgt.Side, tgt.Label, bone.name, F(best), bestSign.ToString(),
                    F(best * bestSign),
                    bestScore.ToString("0.000", CultureInfo.InvariantCulture),
                    F(worldAxis * bestSign),
                }));
                done.Add(tgt);
                poseLocal[tgt.Side + "|" + tgt.Label] = best * bestSign;
                worldAxes[tgt.Side + "|" + tgt.Label] = worldAxis * bestSign;
                log.AppendLine(tgt.Side + " " + tgt.Label + " -> local " + F(best * bestSign)
                    + " world (" + F(worldAxis * bestSign) + ") score " + bestScore.ToString("0.00", CultureInfo.InvariantCulture));
            }

            // Second pass: one fixed camera per hand so every joint is comparable.
            foreach (var side in new[] { "Left", "Right" })
            {
                var sideTargets = done.Where(t => t.Side == side).ToList();
                if (sideTargets.Count == 0) continue;

                var avg = Vector3.zero;
                foreach (var t in sideTargets)
                {
                    var a = worldAxes[side + "|" + t.Label];
                    if (avg != Vector3.zero && Vector3.Dot(avg, a) < 0) a = -a;
                    avg += a;
                }
                avg.Normalize();

                var hand = sideTargets[0].Hand;
                var indexBase = Descend(hand, "Index1") ?? hand;
                var littleBase = Descend(hand, "Little1") ?? hand;
                var knuckle = (littleBase.position - indexBase.position).normalized;
                var up = Vector3.Cross(knuckle, avg).normalized;
                if (up.sqrMagnitude < 0.5f) up = Vector3.up;
                var rot = Quaternion.LookRotation(-avg, up);

                var radius = 0.06f;
                foreach (var c in hand.GetComponentsInChildren<Transform>(true))
                    radius = Mathf.Max(radius, Vector3.Distance(hand.position, c.position));

                foreach (var t in sideTargets)
                {
                    foreach (var angle in new[] { 0f, 45f, 90f })
                    {
                        shots.Add(new Shot
                        {
                            Bone = t.Bone,
                            Local = rest[t.Bone] * Quaternion.AngleAxis(angle, poseLocal[side + "|" + t.Label]),
                            CamPos = hand.position + avg * 0.8f,
                            CamRot = rot,
                            OrthoSize = radius * 1.7f,
                            File = string.Format(CultureInfo.InvariantCulture, "{0}_fixed_{1}_{2:000}.png",
                                side, t.Label.Replace(' ', '_'), (int)angle),
                        });
                    }
                }
            }

            rows.AddRange(outRows);
            File.WriteAllText(Path.Combine(outDir, "axes.txt"), string.Join("\n", rows), new UTF8Encoding(false));

            running = true;
            EditorApplication.update += Tick;
            EditorApplication.QueuePlayerLoopUpdate();
            log.AppendLine("queued " + shots.Count + " shots for " + totalBones + " bones");
        }
        catch (Exception ex)
        {
            FinishWith("RENDER FAILED\n" + ex);
        }
    }

    static void Tick()
    {
        try
        {
            if (index > 0 && index - 1 < shots.Count) Capture(shots[index - 1]);
            if (index >= shots.Count) { Finish(); return; }
            Apply(shots[index]);
            index++;
            EditorApplication.QueuePlayerLoopUpdate();
            InternalEditorUtility.RepaintAllViews();
        }
        catch (Exception ex)
        {
            FinishWith("RENDER FAILED at " + index + "\n" + ex);
        }
    }

    static void Apply(Shot s)
    {
        s.Bone.localRotation = s.Local;
        cam.orthographicSize = s.OrthoSize;
        camGo.transform.position = s.CamPos;
        camGo.transform.rotation = s.CamRot;
    }

    static void Capture(Shot s)
    {
        cam.Render();
        RenderTexture.active = rt;
        tex.ReadPixels(new Rect(0, 0, Size, Size), 0, 0);
        tex.Apply();
        RenderTexture.active = null;
        File.WriteAllBytes(Path.Combine(outDir, s.File), tex.EncodeToPNG());
    }

    static void Finish()
    {
        EditorApplication.update -= Tick;
        running = false;
        foreach (var kv in rest) if (kv.Key) kv.Key.localRotation = kv.Value;
        foreach (var kv in lightRest) if (kv.Key) kv.Key.intensity = kv.Value;
        if (cam) cam.targetTexture = null;
        if (rt) { rt.Release(); UnityEngine.Object.DestroyImmediate(rt); }
        if (camGo) UnityEngine.Object.DestroyImmediate(camGo);
        if (tex) UnityEngine.Object.DestroyImmediate(tex);
        log.AppendLine("captured " + shots.Count + " shots");
        Write(log.ToString());
        Debug.Log("[BoneRender] done: " + shots.Count + " shots, " + totalBones + " bones");
    }

    static void FinishWith(string text)
    {
        EditorApplication.update -= Tick;
        running = false;
        Write(text + "\n\n" + log);
        Debug.LogError("[BoneRender] " + text);
    }

    static void Write(string text)
    {
        Directory.CreateDirectory(OutDir);
        File.WriteAllText(Path.Combine(OutDir, "log.txt"), text, new UTF8Encoding(false));
    }

    static Transform SetupTip(Transform bone, out Transform tip)
    {
        tip = Farthest(bone);
        if (bone.childCount > 0 || bone.parent == null) return null;
        // Leaf joints have no child to measure, so probe a point past the bone
        // along the direction it grew from its parent.
        var go = new GameObject("__probe") { hideFlags = HideFlags.HideAndDontSave };
        var probe = go.transform;
        probe.position = bone.position + (bone.position - bone.parent.position) * 0.9f;
        probe.SetParent(bone, true);
        tip = probe;
        return probe;
    }

    static string F(Vector3 v)
    {
        return v.x.ToString("0.00", CultureInfo.InvariantCulture) + ","
             + v.y.ToString("0.00", CultureInfo.InvariantCulture) + ","
             + v.z.ToString("0.00", CultureInfo.InvariantCulture);
    }

    static string axisName(Vector3 v)
    {
        if (v == Vector3.right) return "X";
        if (v == Vector3.up) return "Y";
        return "Z";
    }

    static Transform Descend(Transform root, string suffix)
    {
        return root.GetComponentsInChildren<Transform>(true)
            .FirstOrDefault(t => t.name.EndsWith(suffix, StringComparison.Ordinal));
    }

    static Transform Farthest(Transform bone)
    {
        var best = bone;
        var bestDist = 0f;
        foreach (var c in bone.GetComponentsInChildren<Transform>(true))
        {
            var d = Vector3.Distance(bone.position, c.position);
            if (d > bestDist) { bestDist = d; best = c; }
        }
        return best;
    }
}
