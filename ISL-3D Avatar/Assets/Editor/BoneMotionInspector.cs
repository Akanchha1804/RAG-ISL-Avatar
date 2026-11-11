// Step-through bone inspector: poses ONE joint at a time so the deformation can
// be judged visually, and restores every rest pose when it closes.
//
// Each bone gets an auto-detected flexion axis (the local axis that curls the
// finger toward the palm). The heuristic can pick the wrong sign, so "Flip"
// reverses it for every bone at once - the eyes decide.
//
// Read-only: nothing is saved.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UniVRM10;

public class BoneMotionInspector : EditorWindow
{
    const string AutoOpenFlag = @"C:\Users\user\AppData\Local\Temp\opencode\bone-motion.request";
    const string FlexReportPath = @"C:\Users\user\AppData\Local\Temp\opencode\flex-axes.txt";
    const string CmdPath = @"C:\Users\user\AppData\Local\Temp\opencode\bone-cmd.txt";
    const string StatusPath = @"C:\Users\user\AppData\Local\Temp\opencode\bone-status.txt";

    class Entry
    {
        public string Group;
        public string Label;
        public Transform Bone;
        public Vector3 FlexAxis;   // local axis, sign included
        public bool HasFlex;
        public Vector3 TipRest;    // where the next joint sat at rest
    }

    static readonly Vector3[] Axes = { Vector3.right, Vector3.up, Vector3.forward };
    static readonly string[] ModeNames = { "X", "Y", "Z", "Flex" };

    Vrm10Instance instance;
    readonly List<Entry> entries = new List<Entry>();
    string[] groups = Array.Empty<string>();
    int groupIndex;
    int index;
    float angle = 40f;
    int mode = 3;           // 0..2 manual axes, 3 = detected flexion axis
    bool animate;
    bool frameOnChange = true;
    Vector2 scroll;
    readonly Dictionary<Transform, Quaternion> rest = new Dictionary<Transform, Quaternion>();
    readonly Dictionary<Transform, int> sign = new Dictionary<Transform, int>();

    Transform Current => index >= 0 && index < entries.Count ? entries[index].Bone : null;
    Entry CurrentEntry => index >= 0 && index < entries.Count ? entries[index] : null;

    [MenuItem("Tools/ISL/Bone Motion Inspector")]
    public static void Open()
    {
        var window = GetWindow<BoneMotionInspector>("Bone Motion");
        window.minSize = new Vector2(380, 520);
        var screenW = Screen.currentResolution.width / EditorGUIUtility.pixelsPerPoint;
        var screenH = Screen.currentResolution.height / EditorGUIUtility.pixelsPerPoint;
        const float w = 390f;
        var h = Mathf.Min(700f, screenH - 150f);
        window.position = new Rect(20f, 110f, Mathf.Min(w, screenW - 40f), h);
        window.Show();
        if (window.entries.Count > 0)
        {
            // Start on an index finger so the first thing shown is a real curl.
            var start = window.entries.FindIndex(x => x.Group == "Left hand" && x.Label == "index proximal");
            window.Select(start >= 0 ? start : 0);
        }
    }

    [InitializeOnLoadMethod]
    static void AutoOpen()
    {
        if (!File.Exists(AutoOpenFlag)) return;
        File.Delete(AutoOpenFlag);
        EditorApplication.delayCall += Open;
    }

    void OnEnable()
    {
        Rebuild();
        EditorApplication.update += Tick;
    }

    void OnDisable()
    {
        EditorApplication.update -= Tick;
        animate = false;
        ResetAll();
    }

    void Rebuild()
    {
        instance = UnityEngine.Object.FindObjectsByType<Vrm10Instance>(FindObjectsSortMode.None).FirstOrDefault();
        entries.Clear();
        if (!instance) return;
        var hum = instance.Humanoid;

        void Add(string group, string label, HumanBodyBones bone)
        {
            if (hum == null) return;
            var t = hum.GetBoneTransform(bone);
            if (!t) return;
            var e = new Entry { Group = group, Label = label, Bone = t };
            DetectFlex(e);
            e.TipRest = Tip(e).position;
            entries.Add(e);
        }

        foreach (var side in new[] { "Left", "Right" })
        {
            var g = side + " hand";
            Add(g, "thumb metacarpal", Parse(side + "ThumbProximal"));
            Add(g, "thumb proximal", Parse(side + "ThumbIntermediate"));
            Add(g, "thumb distal", Parse(side + "ThumbDistal"));
            Add(g, "index proximal", Parse(side + "IndexProximal"));
            Add(g, "index intermediate", Parse(side + "IndexIntermediate"));
            Add(g, "index distal", Parse(side + "IndexDistal"));
            Add(g, "middle proximal", Parse(side + "MiddleProximal"));
            Add(g, "middle intermediate", Parse(side + "MiddleIntermediate"));
            Add(g, "middle distal", Parse(side + "MiddleDistal"));
            Add(g, "ring proximal", Parse(side + "RingProximal"));
            Add(g, "ring intermediate", Parse(side + "RingIntermediate"));
            Add(g, "ring distal", Parse(side + "RingDistal"));
            Add(g, "little proximal", Parse(side + "LittleProximal"));
            Add(g, "little intermediate", Parse(side + "LittleIntermediate"));
            Add(g, "little distal", Parse(side + "LittleDistal"));

            var a = side + " arm";
            Add(a, "wrist / hand", Parse(side + "Hand"));
            Add(a, "lower arm", Parse(side + "LowerArm"));
            Add(a, "upper arm", Parse(side + "UpperArm"));
            Add(a, "shoulder", Parse(side + "Shoulder"));
        }
        Add("torso", "hips", HumanBodyBones.Hips);
        Add("torso", "spine", HumanBodyBones.Spine);
        Add("torso", "chest", HumanBodyBones.Chest);
        Add("torso", "upper chest", HumanBodyBones.UpperChest);
        Add("torso", "neck", HumanBodyBones.Neck);
        Add("torso", "head", HumanBodyBones.Head);
        foreach (var side in new[] { "Left", "Right" })
        {
            Add("legs", side.ToLowerInvariant() + " upper leg", Parse(side + "UpperLeg"));
            Add("legs", side.ToLowerInvariant() + " lower leg", Parse(side + "LowerLeg"));
            Add("legs", side.ToLowerInvariant() + " foot", Parse(side + "Foot"));
            Add("legs", side.ToLowerInvariant() + " toes", Parse(side + "Toes"));
        }

        groups = entries.Select(e => e.Group).Distinct().ToArray();
        index = Mathf.Clamp(index, 0, Mathf.Max(0, entries.Count - 1));
        groupIndex = Mathf.Max(0, Array.IndexOf(groups, entries.Count > 0 ? entries[index].Group : ""));
        rest.Clear();

        try
        {
            var lines = entries.Select(x => string.Join("|",
                x.Group, x.Label, x.Bone.name,
                x.FlexAxis.x.ToString("0.000", CultureInfo.InvariantCulture),
                x.FlexAxis.y.ToString("0.000", CultureInfo.InvariantCulture),
                x.FlexAxis.z.ToString("0.000", CultureInfo.InvariantCulture),
                x.HasFlex ? "flex" : "none"));
            File.WriteAllLines(FlexReportPath, lines);
        }
        catch (Exception) { }
    }

    // A finger flexes by rotating about the knuckle line (index -> little), which
    // is perpendicular to both the finger and the palm normal. Rotating about the
    // palm normal instead would splay the fingers sideways, which is what an axis
    // search that just "moves the tip toward the palm" picks by mistake.
    //
    // The axis is derived directly: rotating about r x d swings the tip toward d.
    static void DetectFlex(Entry e)
    {
        var bone = e.Bone;
        var hand = Ancestor(bone, "_Hand");
        if (!hand) { DetectLimbFlex(e); return; }

        var indexBase = Descend(hand, "Index1");
        var littleBase = Descend(hand, "Little1");
        var thumbTip = Descend(hand, "Thumb3");
        if (!indexBase || !littleBase || !thumbTip) { e.HasFlex = false; return; }

        var go = new GameObject("__probe") { hideFlags = HideFlags.HideAndDontSave };
        var probe = go.transform;
        var tip = Farthest(bone);
        if (bone.childCount == 0 && bone.parent != null)
        {
            probe.position = bone.position + (bone.position - bone.parent.position) * 0.9f;
            probe.SetParent(bone, true);
            tip = probe;
        }

        var finger = (tip.position - bone.position).normalized;
        var knuckle = (littleBase.position - indexBase.position).normalized;
        if (finger.sqrMagnitude < 0.5f || knuckle.sqrMagnitude < 0.5f) { e.HasFlex = false; return; }

        var palmNormal = Vector3.Cross(finger, knuckle).normalized;
        var knuckleCentre = (indexBase.position + littleBase.position) * 0.5f;
        var palmCentre = Vector3.Lerp(hand.position, knuckleCentre, 0.5f);

        // Which way does the palm face? The thumb curls toward the palm, so the
        // normal of its own rest bend points at the palm side.
        var thumb1 = Descend(hand, "Thumb1");
        var thumb2 = Descend(hand, "Thumb2");
        var thumbBend = thumb1 && thumb2
            ? Vector3.Cross(thumb2.position - thumb1.position, thumbTip.position - thumb2.position)
            : Vector3.zero;

        var side = thumbBend.magnitude > 1e-6f
            ? Mathf.Sign(Vector3.Dot(thumbBend, palmNormal))
            : Mathf.Sign(Vector3.Dot(thumbTip.position - palmCentre, palmNormal));
        if (side == 0f) side = 1f;
        var palmPoint = palmCentre + palmNormal * side * 0.02f;

        // Flex about the knuckle line, picking the direction that swings the tip
        // toward the palm.
        var axisWorld = knuckle;
        var localAxis = bone.InverseTransformDirection(axisWorld);
        var start = bone.localRotation;
        var tipRest = tip.position;
        var bestSign = 1;
        var bestScore = float.NegativeInfinity;
        foreach (var s in new[] { 1, -1 })
        {
            bone.localRotation = start * Quaternion.AngleAxis(45f * s, localAxis);
            var moved = tip.position - tipRest;
            bone.localRotation = start;
            if (moved.magnitude < 1e-6f) continue;
            var score = Vector3.Dot(moved.normalized, (palmPoint - tipRest).normalized);
            if (score > bestScore) { bestScore = score; bestSign = s; }
        }
        bone.localRotation = start;
        UnityEngine.Object.DestroyImmediate(go);

        e.HasFlex = true;
        e.FlexAxis = localAxis * bestSign;
    }

    // Arm, leg and spine bones have no palm to aim at, and the elbow/knee rest at
    // a dead-straight 0 degrees, so the hinge cannot be measured from geometry.
    // Instead pick the local axis that swings the bone's tip along the motion that
    // joint actually performs: elbows and hips forward, knees backward, spine and
    // neck forward.
    static void DetectLimbFlex(Entry e)
    {
        var bone = e.Bone;
        var forward = Forward();
        if (forward.sqrMagnitude < 0.5f) { e.HasFlex = false; return; }

        var backwards = e.Group == "legs" && e.Label.Contains("lower leg");
        var target = backwards ? -forward : forward;

        var tip = Farthest(bone);
        var start = bone.localRotation;
        var tipRest = tip.position;

        var best = Vector3.zero;
        var bestSign = 1;
        var bestScore = float.NegativeInfinity;
        foreach (var axis in Axes)
        {
            foreach (var s in new[] { 1, -1 })
            {
                bone.localRotation = start * Quaternion.AngleAxis(45f * s, axis);
                var moved = tip.position - tipRest;
                bone.localRotation = start;
                if (moved.magnitude < 1e-5f) continue;
                var score = Vector3.Dot(moved.normalized, target);
                if (score > bestScore) { bestScore = score; best = axis; bestSign = s; }
            }
        }

        e.HasFlex = best != Vector3.zero;
        e.FlexAxis = best * bestSign;
    }

    // The avatar's forward direction, taken from a foot so it does not depend on
    // the root transform being identity.
    static Vector3 Forward()
    {
        var toes = UnityEngine.Object.FindObjectsByType<Transform>(FindObjectsSortMode.None)
            .FirstOrDefault(t => t.name.EndsWith("_ToeBase", StringComparison.Ordinal));
        if (!toes || !toes.parent) return Vector3.zero;
        var d = toes.position - toes.parent.position;
        d.y = 0f;
        return d.normalized;
    }

    static HumanBodyBones Parse(string name)
    {
        return (HumanBodyBones)Enum.Parse(typeof(HumanBodyBones), name, true);
    }

    Vector3 AxisFor()
    {
        var e = CurrentEntry;
        if (mode < 3) return Axes[mode];
        if (e == null || !e.HasFlex) return Vector3.forward;
        return e.FlexAxis * (sign.TryGetValue(e.Bone, out var s) ? s : 1);
    }

    void FlipCurrent()
    {
        var t = Current;
        if (!t) return;
        sign[t] = -(sign.TryGetValue(t, out var s) ? s : 1);
        Pose();
        if (frameOnChange) Frame(t);
    }

    void FlipGroup()
    {
        var e = CurrentEntry;
        if (e == null) return;
        foreach (var other in entries.Where(x => x.Group == e.Group))
        {
            sign[other.Bone] = -(sign.TryGetValue(other.Bone, out var s) ? s : 1);
        }
        Pose();
        if (frameOnChange) Frame(Current);
    }

    void Tick()
    {
        ReadCommands();
        if (!animate) return;
        angle = Mathf.Sin((float)EditorApplication.timeSinceStartup * 2f) * 50f;
        Pose();
        Repaint();
    }

    // Lets the window be driven from a file instead of the mouse, which keeps the
    // audit reproducible: one line per command, deleted after it runs.
    void ReadCommands()
    {
        if (!File.Exists(CmdPath)) return;
        string[] lines;
        try { lines = File.ReadAllLines(CmdPath); }
        catch (IOException) { return; }
        File.Delete(CmdPath);
        foreach (var raw in lines)
        {
            var line = raw.Trim();
            if (line.Length == 0) continue;
            var p = line.Split('|');
            switch (p[0])
            {
                case "select":
                    var i = p.Length > 2
                        ? entries.FindIndex(x => x.Group == p[1] && x.Label == p[2])
                        : entries.FindIndex(x => x.Group == p[1]);
                    if (i >= 0) { animate = false; Select(i); }
                    break;
                case "angle":
                    angle = float.Parse(p[1], CultureInfo.InvariantCulture);
                    animate = false;
                    Pose();
                    break;
                case "mode":
                    mode = int.Parse(p[1]);
                    Pose();
                    break;
                case "flip":
                    FlipCurrent();
                    break;
                case "flipgroup":
                    FlipGroup();
                    break;
                case "reset":
                    ResetCurrent();
                    angle = 0f;
                    animate = false;
                    break;
                case "resetall":
                    ResetAll();
                    angle = 0f;
                    animate = false;
                    break;
                case "framecam":
                    Frame(Current);
                    break;
                case "step":
                    Step(int.Parse(p[1]));
                    break;
            }
        }
        Report();
        Repaint();
    }

    void Report()
    {
        var e = CurrentEntry;
        if (e == null) return;
        var t = e.Bone;
        var world = t.TransformDirection(AxisFor());
        var lines = new[]
        {
            "group|" + e.Group,
            "label|" + e.Label,
            "bone|" + t.name,
            "mode|" + ModeNames[Mathf.Clamp(mode, 0, 3)],
            "flexLocal|" + (e.HasFlex ? e.FlexAxis.ToString("0.000") : "none"),
            "axisLocal|" + AxisFor().ToString("0.000"),
            "axisWorld|" + world.ToString("0.000"),
            "angle|" + angle.ToString("0.0", CultureInfo.InvariantCulture),
            "euler|" + t.localEulerAngles.ToString("0.0"),
            "tipMoved|" + (Tip(e).position - e.TipRest).magnitude.ToString("0.0000", CultureInfo.InvariantCulture),
            "tipDelta|" + (Tip(e).position - e.TipRest).ToString("0.000"),
            "boneDir|" + tipDir(t).ToString("0.000"),
            "tipBone|" + Tip(e).name,
            "tipArm|" + (e.TipRest - t.position).magnitude.ToString("0.0000", CultureInfo.InvariantCulture),
            "radius|" + (Tip(e).position - t.position).magnitude.ToString("0.0000", CultureInfo.InvariantCulture),
        };
        try { File.WriteAllLines(StatusPath, lines); } catch (Exception) { }
    }

    static Transform Tip(Entry e)
    {
        return Child(e.Bone) ?? e.Bone;
    }

    void Pose()
    {
        var t = Current;
        if (!t) return;
        if (!rest.ContainsKey(t)) rest[t] = t.localRotation;
        t.localRotation = rest[t] * Quaternion.AngleAxis(angle, AxisFor());
        // Without an explicit repaint the Scene view keeps the previous frame and
        // the bend is invisible even though the transform moved.
        SceneView.RepaintAll();
        EditorApplication.QueuePlayerLoopUpdate();
    }

    void ResetCurrent()
    {
        var t = Current;
        if (t && rest.TryGetValue(t, out var q)) t.localRotation = q;
        SceneView.RepaintAll();
        EditorApplication.QueuePlayerLoopUpdate();
    }

    void ResetAll()
    {
        foreach (var kv in rest)
        {
            if (kv.Key) kv.Key.localRotation = kv.Value;
        }
        SceneView.RepaintAll();
        EditorApplication.QueuePlayerLoopUpdate();
    }

    void Select(int i)
    {
        if (entries.Count == 0) return;
        ResetCurrent();
        index = Mathf.Clamp(i, 0, entries.Count - 1);
        if (Mathf.Abs(angle) < 1f) angle = 40f;
        groupIndex = Mathf.Max(0, Array.IndexOf(groups, entries[index].Group));
        Pose();
        if (frameOnChange) Frame(Current);
    }

    void Step(int delta)    {
        if (entries.Count == 0) return;
        Select((index + delta + entries.Count) % entries.Count);
    }

    void Frame(Transform t)
    {
        if (!t) return;
        Selection.activeTransform = t;
        var view = SceneView.lastActiveSceneView;
        if (!view) return;
        var shaded = SceneView.GetBuiltinCameraMode(DrawCameraMode.Normal);
        if (shaded != null) view.cameraMode = shaded;

        var hand = Ancestor(t, "_Hand");
        var reach = 0.3f;
        var axisWorld = t.TransformDirection(AxisFor());
        var boneDir = tipDir(t);
        var look = view.rotation * Vector3.forward;

        if (axisWorld.sqrMagnitude > 1e-6f)
        {
            // Look down the flexion axis: rotation about it is then a pure in-plane
            // swing, the clearest read on a hinge.
            look = axisWorld.normalized;
            if (!hand && boneDir.sqrMagnitude > 1e-6f)
            {
                // Swing 20 degrees around the bone so the limb shows some width
                // instead of a paper-thin edge, without foreshortening the bend.
                look = (Quaternion.AngleAxis(20f, boneDir) * look).normalized;
            }
            reach = hand ? 0.16f : Mathf.Clamp(tipLength(t) * 2.4f, 0.45f, 1.4f);
        }

        // Up reference: the bone itself, laid across the frame. A leg bone points
        // down, so take its negative or the whole view comes out upside down.
        var upRef = boneDir.sqrMagnitude > 1e-6f ? boneDir : Vector3.up;
        if (Vector3.Dot(upRef, Vector3.up) < 0f) upRef = -upRef;
        if (Mathf.Abs(Vector3.Dot(upRef, look)) > 0.95f) upRef = Vector3.up;
        if (Mathf.Abs(Vector3.Dot(upRef, look)) > 0.95f) upRef = Vector3.forward;
        var up = (upRef - look * Vector3.Dot(upRef, look)).normalized;

        view.LookAt(t.position, Quaternion.LookRotation(look, up), reach);
        view.Repaint();
    }

    // Direction the bone actually points, using the first real child (skipping the
    // sleeve/hair helper bones so the aim is not skewed by cloth).
    static Vector3 tipDir(Transform t)
    {
        var child = Child(t);
        if (!child) return Vector3.zero;
        return (child.position - t.position).normalized;
    }

    static float tipLength(Transform t)
    {
        var child = Child(t);
        return child ? Vector3.Distance(child.position, t.position) : 0.1f;
    }

    static Transform Child(Transform t)
    {
        for (var i = 0; i < t.childCount; i++)
        {
            var c = t.GetChild(i);
            if (!c.name.Contains("_Sec_")) return c;
        }
        return t.childCount > 0 ? t.GetChild(0) : null;
    }

    static Transform Ancestor(Transform t, string fragment)
    {
        while (t)
        {
            if (t.name.Contains(fragment)) return t;
            t = t.parent;
        }
        return null;
    }

    static Transform Descend(Transform root, string suffix)
    {
        return root.GetComponentsInChildren<Transform>(true)
            .FirstOrDefault(x => x.name.EndsWith(suffix, StringComparison.Ordinal));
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

    void OnGUI()
    {
        if (!instance)
        {
            EditorGUILayout.HelpBox("No Vrm10Instance in the open scene. Open SampleScene and press Refresh.", MessageType.Warning);
            if (GUILayout.Button("Refresh")) Rebuild();
            return;
        }
        if (entries.Count == 0)
        {
            EditorGUILayout.HelpBox("Avatar found but no humanoid bones were mapped.", MessageType.Error);
            if (GUILayout.Button("Refresh")) Rebuild();
            return;
        }

        var e = entries[index];
        EditorGUILayout.LabelField(instance.name + "   -   bone " + (index + 1) + " / " + entries.Count, EditorStyles.miniLabel);
        EditorGUILayout.LabelField(e.Group + ": " + e.Label, EditorStyles.boldLabel);
        EditorGUILayout.LabelField(e.Bone.name, EditorStyles.miniLabel);
        EditorGUILayout.Space();

        using (new EditorGUILayout.HorizontalScope())
        {
            if (GUILayout.Button("< Prev")) Step(-1);
            if (GUILayout.Button("Next >")) Step(1);
            if (GUILayout.Button("Reset bone")) { ResetCurrent(); angle = 0f; animate = false; }
        }

        EditorGUI.BeginChangeCheck();
        mode = GUILayout.Toolbar(mode, ModeNames);
        if (EditorGUI.EndChangeCheck()) { animate = false; Pose(); }

        if (mode == 3)
        {
            using (new EditorGUILayout.HorizontalScope())
            {
                if (GUILayout.Button("Flip this bone")) FlipCurrent();
                if (GUILayout.Button("Flip whole hand")) FlipGroup();
            }
            var s = sign.TryGetValue(e.Bone, out var sv) ? sv : 1;
            EditorGUILayout.LabelField(e.HasFlex
                ? "flexion axis " + (s > 0 ? "+" : "-") + e.FlexAxis.ToString("0.00")
                : "no flexion axis for this bone", EditorStyles.miniLabel);
        }

        EditorGUI.BeginChangeCheck();
        angle = EditorGUILayout.Slider("Bend", angle, -90f, 90f);
        if (EditorGUI.EndChangeCheck()) { animate = false; Pose(); }

        using (new EditorGUILayout.HorizontalScope())
        {
            if (GUILayout.Button("Rest")) { angle = 0f; animate = false; Pose(); }
            if (GUILayout.Button("15")) { angle = 15f; animate = false; Pose(); }
            if (GUILayout.Button("45")) { angle = 45f; animate = false; Pose(); }
            if (GUILayout.Button("90")) { angle = 90f; animate = false; Pose(); }
            if (GUILayout.Button("-45")) { angle = -45f; animate = false; Pose(); }
        }

        animate = EditorGUILayout.Toggle("Sweep", animate);
        frameOnChange = EditorGUILayout.Toggle("Frame camera on change", frameOnChange);
        EditorGUILayout.Space();

        var newGroup = EditorGUILayout.Popup("Jump to", groupIndex, groups);
        if (newGroup != groupIndex)
        {
            groupIndex = newGroup;
            var first = entries.FindIndex(x => x.Group == groups[groupIndex]);
            if (first >= 0) Select(first);
        }

        scroll = EditorGUILayout.BeginScrollView(scroll, GUILayout.MinHeight(120), GUILayout.ExpandHeight(true));
        for (var i = 0; i < entries.Count; i++)
        {
            using (new EditorGUILayout.HorizontalScope())
            {
                if (i == index) EditorGUILayout.LabelField(">", GUILayout.Width(12));
                else EditorGUILayout.Space(12);
                if (GUILayout.Toggle(i == index, entries[i].Group + " / " + entries[i].Label, "Button") && i != index)
                {
                    Select(i);
                }
            }
        }
        EditorGUILayout.EndScrollView();

        using (new EditorGUILayout.HorizontalScope())
        {
            if (GUILayout.Button("Reset all")) { ResetAll(); angle = 0f; animate = false; }
            if (GUILayout.Button("Frame camera")) Frame(Current);
            if (GUILayout.Button("Refresh")) Rebuild();
        }

        if (GUILayout.Button("Close and restore rest pose")) Close();

        EditorGUILayout.HelpBox(
            "Only the selected joint bends; every other bone stays at rest.\n\n" +
            "Flex is the axis this rig actually rotates on. Fingers and the wrist use " +
            "the knuckle line, which curls toward the palm. Limbs use a direction test: " +
            "elbows and hips forward, knees backward, spine and neck forward.\n\n" +
            "If one joint looks reversed, Flip this bone. Flip whole hand does the same " +
            "for every joint in the current group. X/Y/Z are raw local axes.\n\n" +
            "Closing restores every rest pose. Nothing is saved.",
            MessageType.Info);
    }
}
