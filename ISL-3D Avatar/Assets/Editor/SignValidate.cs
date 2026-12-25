// Measures the retarget instead of eyeballing it.
//
// Two questions, two kinds of number:
//
//  1. Handshape - does the avatar's finger keep the signer's joint angles?
//     For every adjacent pair of bone segments, compare the angle between the
//     signer's landmark segments with the angle between the posed segments.
//     These are rotation-invariant, so they test the fingers alone.
//
//  2. Aim - does each posed segment point where the recorded segment points?
//     Compare the posed world direction against the same landmark segment
//     pushed through the image->world rotation.
//
// Tools > ISL > Validate Retarget   writes the report and restores the rest pose.
// It can also be started from a flag file, which is how the automation runs it.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEngine;
using UniVRM10;

public static class SignValidate
{
    const string RequestFlag = @"C:\Users\user\AppData\Local\Temp\opencode\sign-validate.request";
    const string ReportPath = @"C:\Users\user\AppData\Local\Temp\opencode\sign-validate.txt";

    [MenuItem("Tools/ISL/Validate Retarget")]
    public static void ValidateNow()
    {
        Run("help_me_landmarks.json");
    }

    // Batch report for the reviewed alphabet. Each letter is measured with the
    // same body/handshape checks as a word sign; no clip is skipped silently.
    [MenuItem("Tools/ISL/Validate Fingerspelling")]
    public static void ValidateFingerspelling()
    {
        var sb = new StringBuilder();
        foreach (var letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        {
            sb.AppendLine("================================================================");
            sb.AppendLine("LETTER " + letter);
            sb.AppendLine("================================================================");
            try
            {
                Body(sb, "fingerspell_" + char.ToLowerInvariant(letter) + ".json");
            }
            catch (Exception ex)
            {
                sb.AppendLine("FAILED: " + ex);
            }
        }
        File.WriteAllText(ReportPath, sb.ToString());
        Debug.Log("[SignValidate] fingerspelling report -> " + ReportPath);
    }

    [InitializeOnLoadMethod]
    static void AutoRun()
    {
        // The payload names the clip, so a clip that was never tuned can be
        // measured without editing code first.
        RequestFile.Register(RequestFlag, payload =>
            Run(string.IsNullOrWhiteSpace(payload) ? "help_me_landmarks.json" : payload.Trim()));
    }

    class Chain
    {
        public string Name;
        public Transform[] Bones;
        public List<float>[] JointError;       // per joint, degrees
        public List<float> ChordError;         // wrist->finger direction, degrees
    }

    static void Run(string clipName)
    {
        var sb = new StringBuilder();
        try
        {
            Body(sb, clipName);
        }
        catch (Exception ex)
        {
            sb.AppendLine("FAILED: " + ex);
        }
        File.WriteAllText(ReportPath, sb.ToString());
        Debug.Log("[SignValidate]\n" + sb);
    }

    static void Body(StringBuilder sb, string clipName)
    {
        var instance = UnityEngine.Object.FindFirstObjectByType<Vrm10Instance>();
        if (!instance)
        {
            // Batch validation has no open scene. Load the same VRM the bake
            // uses, without touching the scene asset.
            var vrmAsset = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/model_isl.vrm");
            if (vrmAsset)
            {
                var go = GameObject.Instantiate(vrmAsset);
                go.name = "ISL Avatar (validation)";
                instance = go.GetComponent<Vrm10Instance>();
                if (!instance) instance = go.GetComponentInChildren<Vrm10Instance>();
            }
        }
        if (!instance)
        {
            sb.AppendLine("no Vrm10Instance in the scene");
            return;
        }

        string error;
        var clip = SignClip.Load(clipName, out error);
        if (clip == null)
        {
            sb.AppendLine(error);
            return;
        }

        var rig = new SignRig(instance);
        rig.Calibrate(clip);
        if (rig.Left == null || rig.Right == null)
        {
            sb.AppendLine("hand bones missing");
            return;
        }

        sb.AppendLine("clip     : " + error);
        sb.AppendLine("scale    : " + (rig.Space.metresPerPixel * 1000f).ToString("0.000") + " mm/px");
        sb.AppendLine("body     : shoulder joints " + (rig.Space.avatarShoulderSpacing * 1000f).ToString("0")
                      + " mm apart, arm " + (rig.Space.avatarReach * 1000f).ToString("0")
                      + " mm, reach scale " + rig.Space.reachScale.ToString("0.000"));
        sb.AppendLine("body px  : " + (rig.Space.bodyMetresPerPixel * 1000f).ToString("0.000")
                      + " mm/px from shoulder spacing");
        sb.AppendLine("forward  : " + F(rig.Space.forward) + "   right: " + F(rig.Space.right));
        sb.AppendLine("origin   : " + F(rig.Space.origin));
        sb.AppendLine("knuckle  : left " + (rig.Left.WristToKnuckle * 1000f).ToString("0.0") + " mm, right "
                      + (rig.Right.WristToKnuckle * 1000f).ToString("0.0") + " mm");
        sb.AppendLine("palm frame orthonormal: left dot(f,n)=" + Vector3.Dot(rig.Left.RestForward, rig.Left.RestNormal).ToString("0.0000")
                      + "  right dot(f,n)=" + Vector3.Dot(rig.Right.RestForward, rig.Right.RestNormal).ToString("0.0000"));
        sb.AppendLine();

        var chains = new Dictionary<string, Chain>();
        var wristErr = new List<float>();      // hand vs the goal the arm was given
        var rawDist = new List<float>();       // raw goal distance from the shoulder
        var overshoot = new List<float>();     // how much of that was out of reach
        var wristAngle = new List<float>();    // hand vs forearm: wrist flexion
        var clearance = new List<float>();     // hand distance from the spine axis
        var handHeight = new List<float>();    // hand height relative to the head
        var elbowError = new List<float>();    // signer vs avatar elbow angle
        var armOffset = new List<float>();     // signer shoulder->wrist distance, mm
        var palmFlip = new List<float>();      // avatar palm normal vs the signer's
        var thumbErr = new List<float>();      // avatar thumb vs the signer's
        int armClamped = 0;
        int clamped = 0, samples = 0;
        int poseSamples = 0, ikSamples = 0;

        // The torso is approximated by a capsule along hips->head; anything
        // closer than this radius reads as the hand being inside the body.
        const float TorsoRadius = 0.15f;
        var hips = instance.Humanoid?.GetBoneTransform(HumanBodyBones.Hips);
        var head = instance.Humanoid?.GetBoneTransform(HumanBodyBones.Head);

        foreach (var frame in clip.frames)
        {
            rig.Apply(frame, clip);

            foreach (var hand in frame.hands)
            {
                if (hand?.landmarks == null || hand.landmarks.Length < 21) continue;
                var side = SignRig.ResolveSide(hand, frame.pose);
                var hr = string.Equals(side, "Left", StringComparison.OrdinalIgnoreCase) ? rig.Left : rig.Right;
                if (hr == null) continue;

                var px = new Vector3[21];
                for (var i = 0; i < 21; i++) px[i] = SignClip.ToPixels(hand.landmarks[i], clip.width, clip.height);
                // Orientation is scored against the same joints the retarget
                // renders from; px stays the reference for wrist position only.
                var h3 = SignRig.HandSource(hand, clip);

                // --- arm reach: was the goal even possible? -------------------
                // Only meaningful for the hand-only fallback; with body pose the
                // hand goes where the measured joint chain puts it.
                var fromPose = rig.PoseArmDirections(hr, frame.pose, out _, out _);
                if (fromPose) poseSamples++; else ikSamples++;

                if (!fromPose)
                {
                    var raw = rig.Space.WristTarget(px[0]);
                    var shoulder = hr.UpperArm.position;
                    var limit = hr.Reach * rig.MaxReachFraction;
                    var dist = Vector3.Distance(raw, shoulder);
                    rawDist.Add(dist * 1000f);
                    overshoot.Add(Mathf.Max(0f, dist - limit) * 1000f);
                    samples++;
                    var goal = dist > limit ? shoulder + (raw - shoulder).normalized * limit : raw;
                    if (dist > limit) clamped++;
                    wristErr.Add(Vector3.Distance(hr.Hand.position, goal) * 1000f);
                }
                else if (rig.SignerArm(frame.pose, hr.Left, out var sShoulder, out var sElbow, out var sWrist))
                {
                    // Elbow bend is rotation invariant, so the signer's angle and
                    // the avatar's can be compared directly.
                    var signerBend = Vector3.Angle(sElbow - sShoulder, sWrist - sElbow);
                    var avatarBend = Vector3.Angle(hr.LowerArm.position - hr.UpperArm.position,
                                                   hr.Hand.position - hr.LowerArm.position);
                    elbowError.Add(Mathf.Abs(signerBend - avatarBend));

                    var wanted = (sWrist - sShoulder).magnitude;
                    armOffset.Add(wanted * 1000f);
                    if (wanted > hr.Reach * rig.MaxReachFraction) armClamped++;
                }

                // --- wrist: can this arm actually bend like that? ------------
                // The knuckles are rigidly attached to the hand bone, so the
                // hand's forward axis is readable straight from positions. The
                // forearm axis is elbow->wrist. A straight wrist is ~0 deg.
                var handForward = (hr.Middle[0].position - hr.Hand.position).normalized;
                var forearm = (hr.Hand.position - hr.LowerArm.position).normalized;
                wristAngle.Add(Vector3.Angle(forearm, handForward));

                // --- torso clearance: is the hand inside the body? ----------
                if (hips && head)
                {
                    clearance.Add(DistanceToSegment(hr.Hand.position, hips.position, head.position) * 1000f);
                    handHeight.Add((hr.Hand.position.y - head.position.y) * 1000f);
                }

                // --- palm orientation: does the palm face the way the signer's did?
                // The old test compared sign(cross(index,little) . thumb) in the
                // two spaces, which is not a chirality test at all: the thumb lies
                // in the palm plane, so that dot product is near zero and its sign
                // is noise. What matters is whether the avatar's palm normal and
                // thumb point the same way as the signer's after the axis mapping.
                // A 180 deg error here means the hand is rolled palm-out, which
                // leaves every finger correctly aimed and only the mesh wrong -
                // exactly the failure the finger metrics cannot see.
                var signerNormal = Vector3.Cross(h3[5] - h3[0], h3[17] - h3[0]).normalized;
                var avatarNormal = Vector3.Cross(hr.Index[0].position - hr.Hand.position,
                                                 hr.Little[0].position - hr.Hand.position).normalized;
                palmFlip.Add(Vector3.Angle(avatarNormal, rig.Space.Direction(signerNormal)));

                var signerThumb = (h3[4] - h3[0]).normalized;
                var avatarThumb = (hr.Thumb[2].position - hr.Hand.position).normalized;
                thumbErr.Add(Vector3.Angle(avatarThumb, rig.Space.Direction(signerThumb)));

                // The thumb keeps its own landmark numbering (1..4); the four
                // fingers each own five landmarks starting at their knuckle.
                Add(hr, "Thumb", 1, hr.Thumb, hr.ThumbAxis);
                Add(hr, "Index", 5, hr.Index, hr.IndexAxis);
                Add(hr, "Middle", 9, hr.Middle, hr.MiddleAxis);
                Add(hr, "Ring", 13, hr.Ring, hr.RingAxis);
                Add(hr, "Little", 17, hr.Little, hr.LittleAxis);

                void Add(HandRig h, string name, int start, Transform[] bones, Vector3[] axes)
                {
                    if (bones == null || axes == null || bones.Length < 2) return;

                    var key = side + " " + name;
                    if (!chains.TryGetValue(key, out var c))
                    {
                        c = new Chain
                        {
                            Name = key,
                            Bones = bones,
                            JointError = new List<float>[bones.Length],
                        };
                        for (var i = 0; i < bones.Length; i++) c.JointError[i] = new List<float>();
                        c.ChordError = new List<float>();
                        chains[key] = c;
                    }

                    var posed = new Vector3[bones.Length];
                    var signer = new Vector3[bones.Length];
                    for (var i = 0; i < bones.Length; i++)
                        posed[i] = (bones[i].rotation * axes[i]).normalized;

                    for (var i = 0; i < bones.Length; i++)
                    {
                        var d = h3[start + i + 1] - h3[start + i];
                        if (d.sqrMagnitude > 1e-8f) signer[i] = d.normalized;
                    }

                    // Joint angles: signer vs posed, both rotation invariant.
                    for (var i = 0; i + 1 < bones.Length; i++)
                    {
                        if (signer[i] == Vector3.zero || signer[i + 1] == Vector3.zero) continue;
                        var want = Vector3.Angle(signer[i], signer[i + 1]);
                        var got = Vector3.Angle(posed[i], posed[i + 1]);
                        c.JointError[i].Add(Mathf.Abs(want - got));
                    }

                    // Whole-finger direction, measured from real bone positions
                    // rather than from the accelerations the code applied: an
                    // independent path through the same data.
                    var posedChord = bones[bones.Length - 1].position - h.Hand.position;
                    var signerChord = h3[start + bones.Length] - h3[0];
                    if (posedChord.sqrMagnitude > 1e-8f && signerChord.sqrMagnitude > 1e-8f)
                        c.ChordError.Add(Vector3.Angle(posedChord.normalized,
                                                       rig.Space.Direction(signerChord).normalized));
                }
            }
        }

        rig.RestoreRest();
        PrefabHygiene.StripBoneRotations(instance.gameObject);
        SceneView.RepaintAll();
        EditorApplication.QueuePlayerLoopUpdate();

        KeyFrames(sb, rig, clip, instance);

        sb.AppendLine("arm source   : pose " + poseSamples + " samples, invented IK " + ikSamples
                      + " samples" + (poseSamples == 0 ? "   (no body pose in this clip)" : ""));
        sb.AppendLine("arm reach    : left " + (rig.Left.Reach * 1000f).ToString("0") + " mm, right "
                      + (rig.Right.Reach * 1000f).ToString("0") + " mm");
        if (samples > 0)
        {
            sb.AppendLine("hand anchor  : " + (rig.Space.forwardOffset * 1000f).ToString("0") + " mm in front of the chest");
            var rd = Stat(rawDist);
            sb.AppendLine("goal distance from shoulder : min " + Min(rawDist).ToString("0") + " mm, mean "
                          + rd.mean.ToString("0") + " mm, max " + rd.max.ToString("0") + " mm");
            sb.AppendLine("out of reach : " + clamped + " of " + samples + " samples, mean overshoot "
                          + Stat(overshoot).mean.ToString("0") + " mm");
            sb.AppendLine("wrist error vs goal : mean " + Stat(wristErr).mean.ToString("0.00") + " mm, max "
                          + Stat(wristErr).max.ToString("0.00") + " mm");
        }
        if (elbowError.Count > 0)
        {
            var ee = Stat(elbowError);
            sb.AppendLine("elbow bend   : signer vs avatar mean error " + ee.mean.ToString("0.0")
                          + " deg, max " + ee.max.ToString("0.0") + " deg");
            var ao = Stat(armOffset);
            sb.AppendLine("wrist offset : signer shoulder->wrist " + ao.mean.ToString("0") + " mm mean, "
                          + Min(armOffset).ToString("0") + ".." + ao.max.ToString("0") + " mm; beyond the avatar's "
                          + (rig.Left.Reach * rig.MaxReachFraction * 1000f).ToString("0") + " mm limit on "
                          + armClamped + " of " + armOffset.Count + " samples");
            var pf = Stat(palmFlip);
            sb.AppendLine("palm normal  : mean error " + pf.mean.ToString("0.0") + " deg, max " + pf.max.ToString("0.0")
                          + " deg; rolled over (>90 deg) on "
                          + palmFlip.Count(a => a > 90f) + " of " + palmFlip.Count + " samples");
            var te = Stat(thumbErr);
            sb.AppendLine("thumb        : mean error " + te.mean.ToString("0.0") + " deg, max " + te.max.ToString("0.0") + " deg");
        }

        var wa = Stat(wristAngle);
        sb.AppendLine("wrist angle  : mean " + wa.mean.ToString("0.0") + " deg, max " + wa.max.ToString("0.0")
                      + " deg   (above ~85 means the hand is folded back on the forearm)");
        var cl = Stat(clearance);
        var inside = clearance.Count(c => c < TorsoRadius * 1000f);
        sb.AppendLine("torso clear  : min " + Min(clearance).ToString("0") + " mm, mean " + cl.mean.ToString("0")
                      + " mm; inside the body on " + inside + " of " + clearance.Count + " samples"
                      + " (radius " + (TorsoRadius * 1000f).ToString("0") + " mm)");
        var hh = Stat(handHeight);
        sb.AppendLine("hand vs head : mean " + hh.mean.ToString("0") + " mm, lowest "
                      + Max(handHeight).ToString("0") + " mm, highest " + Min(handHeight).ToString("0")
                      + " mm   (0 = ear height, positive = above the head)");
        sb.AppendLine();

        sb.AppendLine("handshape, degrees");
        sb.AppendLine("chain              joint angles        finger direction");
        foreach (var c in chains.Values.OrderBy(c => c.Name))
        {
            var jnt = new List<float>();
            foreach (var l in c.JointError) jnt.AddRange(l);
            var j = Stat(jnt);
            var ch = Stat(c.ChordError);
            sb.AppendLine(c.Name.PadRight(18)
                          + " mean " + j.mean.ToString("0.00").PadLeft(6) + "  max " + j.max.ToString("0.00").PadLeft(7)
                          + "    mean " + ch.mean.ToString("0.00").PadLeft(6) + "  max " + ch.max.ToString("0.00").PadLeft(7));
        }

        sb.AppendLine();
        sb.AppendLine("joint angles are what the retarget controls, so they should read ~0: that");
        sb.AppendLine("confirms the clip's handshape survives the transfer. finger direction is read");
        sb.AppendLine("back from posed bone positions, and can be non-zero.");
        sb.AppendLine();

        // --- one frame in full, to see where the arm actually ends up --------
        var probe = clip.frames.FirstOrDefault(f => f.hands != null && f.hands.Length >= 2) ?? clip.frames[0];
        rig.Apply(probe, clip);
        sb.AppendLine("frame " + probe.frame_index + " arm detail");
        foreach (var hand in probe.hands)
        {
            var side = SignRig.ResolveSide(hand, probe.pose);
            var hr = string.Equals(side, "Left", StringComparison.OrdinalIgnoreCase) ? rig.Left : rig.Right;
            if (hr == null || hr.UpperArm == null || hr.LowerArm == null) continue;
            var px = new Vector3[21];
            for (var i = 0; i < 21; i++) px[i] = SignClip.ToPixels(hand.landmarks[i], clip.width, clip.height);
            var shoulder = hr.UpperArm.position;
            var elbow = hr.LowerArm.position;
            sb.AppendLine("  " + side + (rig.PoseArmDirections(hr, probe.pose, out _, out _) ? "  (posed from body)" : "  (invented IK)"));
            sb.AppendLine("    upperArm parent " + (hr.UpperArm.parent ? hr.UpperArm.parent.name : "-")
                          + ", children " + Names(hr.UpperArm));
            sb.AppendLine("    lowerArm children " + Names(hr.LowerArm)
                          + "   hand is child0: " + (hr.LowerArm.childCount > 0 && hr.LowerArm.GetChild(0) == hr.Hand));
            sb.AppendLine("    l1 upper->elbow " + (Vector3.Distance(shoulder, elbow) * 1000f).ToString("0.0")
                          + " mm,  l2 elbow->hand " + (Vector3.Distance(elbow, hr.Hand.position) * 1000f).ToString("0.0") + " mm");
            sb.AppendLine("    shoulder " + F(shoulder) + "  elbow " + F(elbow));
            sb.AppendLine("    hand     " + F(hr.Hand.position));

            if (rig.SignerArm(probe.pose, hr.Left, out var sShoulder, out var sElbow, out var sWrist))
            {
                sb.AppendLine("    signer   shoulder " + F(sShoulder) + "  elbow " + F(sElbow) + "  wrist " + F(sWrist));
                sb.AppendLine("    signer   upper " + (Vector3.Distance(sShoulder, sElbow) * 1000f).ToString("0.0")
                              + " mm, forearm " + (Vector3.Distance(sElbow, sWrist) * 1000f).ToString("0.0") + " mm");
            }
            else
            {
                var goal = rig.Space.WristTarget(px[0]);
                sb.AppendLine("    goal     " + F(goal));
                sb.AppendLine("    |goal-shoulder| " + (Vector3.Distance(goal, shoulder) * 1000f).ToString("0.0")
                              + " mm   |hand-goal| " + (Vector3.Distance(hr.Hand.position, goal) * 1000f).ToString("0.0") + " mm");
            }
        }
        rig.RestoreRest();
        SceneView.RepaintAll();
        EditorApplication.QueuePlayerLoopUpdate();
        sb.AppendLine();
        sb.AppendLine("raw report written to " + ReportPath);
    }

    // A handful of frames in full detail, because the summary cannot show which
    // side a hand ended up on or how high it is. The avatar's x is printed
    // relative to the model root so the sign is readable at a glance: on this
    // avatar the character's right is +x, which appears on the left of a
    // front-facing view.
    //
    // Both arms are printed on every sampled frame, not only the ones whose hand
    // was detected: an arm posed from the body alone is exactly the case that
    // used to freeze, so it has to be visible in the report.
    static void KeyFrames(StringBuilder sb, SignRig rig, SignClipData clip, Vrm10Instance instance)
    {
        var head = instance.Humanoid?.GetBoneTransform(HumanBodyBones.Head);
        var root = instance.transform.position;
        sb.AppendLine();
        sb.AppendLine("key frames, mm; avatar x is relative to the model root, y relative to the head bone");
        sb.AppendLine("frame arm  source  wrist(avatar)      shoulder(avatar)   source wrist px  source offset(mm)");
        foreach (var fi in new[] { 0, 10, 20, 30, 40, 50, 60, 70 })
        {
            if (fi >= clip.frames.Length) break;
            var frame = clip.frames[fi];
            rig.Apply(frame, clip);

            foreach (var hr in new[] { rig.Left, rig.Right })
            {
                if (hr?.Hand == null) continue;
                var side = hr.Left ? "Left" : "Right";

                // Which wrist pixel the frame supplied: the hand's own landmark
                // when the detector saw it, otherwise the body pose's wrist.
                string source = "pose";
                Vector2 wristPx = Vector2.zero;
                foreach (var hand in frame.hands)
                {
                    if (hand?.landmarks == null || hand.landmarks.Length < 21) continue;
                    if (!string.Equals(SignRig.ResolveSide(hand, frame.pose), side, StringComparison.OrdinalIgnoreCase)) continue;
                    var w = SignClip.ToPixels(hand.landmarks[0], clip.width, clip.height);
                    wristPx = new Vector2(w.x, w.y);
                    source = "hand";
                    break;
                }
                var poseWrist = frame.pose?.landmarks != null && frame.pose.landmarks.Length > 16
                              ? frame.pose.landmarks[hr.Left ? 15 : 16] : null;
                if (source == "pose")
                {
                    if (!Usable(poseWrist)) continue;
                    wristPx = new Vector2(poseWrist.x * clip.width, poseWrist.y * clip.height);
                }

                var paw = hr.Hand.position;
                var sh = hr.UpperArm ? hr.UpperArm.position : Vector3.zero;
                var line = "f" + fi.ToString("D2") + "  " + side.PadRight(5) + " " + source.PadRight(6)
                           + "(" + ((paw.x - root.x) * 1000f).ToString("0").PadLeft(5) + ", "
                           + ((paw.y - (head ? head.position.y : 0f)) * 1000f).ToString("0").PadLeft(5) + ")"
                           + "  (" + ((sh.x - root.x) * 1000f).ToString("0").PadLeft(4) + ", "
                           + ((sh.y - (head ? head.position.y : 0f)) * 1000f).ToString("0").PadLeft(4) + ")"
                           + "   (" + (wristPx.x / clip.width).ToString("0.00") + ", "
                           + (wristPx.y / clip.height).ToString("0.00") + ")";

                var shoulderLm = frame.pose?.landmarks != null && frame.pose.landmarks.Length > 16
                               ? frame.pose.landmarks[hr.Left ? 11 : 12] : null;
                if (Usable(shoulderLm))
                {
                    var dx = (wristPx.x - shoulderLm.x * clip.width) * rig.Space.bodyMetresPerPixel * 1000f;
                    var dy = (wristPx.y - shoulderLm.y * clip.height) * rig.Space.bodyMetresPerPixel * 1000f;
                    line += "   (" + dx.ToString("0").PadLeft(4) + ", " + dy.ToString("0").PadLeft(4) + ")";
                }
                line += "  fwd " + ((paw.z - sh.z) * 1000f).ToString("0").PadLeft(4);
                sb.AppendLine(line);
            }
        }

        // Leave the model exactly as it was found: this is only a report.
        rig.RestoreRest();
        PrefabHygiene.StripBoneRotations(instance.gameObject);
        SceneView.RepaintAll();
        EditorApplication.QueuePlayerLoopUpdate();
    }

    // Same test the retarget uses: a landmark that is present and not clearly
    // hidden by the body.
    static bool Usable(LandmarkPoint p)
    {
        return p != null && !float.IsNaN(p.x) && !float.IsNaN(p.y)
               && (p.visibility <= 0f || p.visibility >= 0.5f);
    }

    static string Names(Transform t)    {
        if (!t) return "-";
        var parts = new string[t.childCount];
        for (var i = 0; i < t.childCount; i++) parts[i] = t.GetChild(i).name;
        return "[" + string.Join(", ", parts) + "]";
    }

    static float Min(List<float> v)
    {
        return v == null || v.Count == 0 ? -1f : v.Min();
    }

    static float Max(List<float> v)
    {
        return v == null || v.Count == 0 ? -1f : v.Max();
    }

    static float DistanceToSegment(Vector3 point, Vector3 a, Vector3 b)
    {
        var ab = b - a;
        if (ab.sqrMagnitude < 1e-10f) return Vector3.Distance(point, a);
        var t = Mathf.Clamp01(Vector3.Dot(point - a, ab) / ab.sqrMagnitude);
        return Vector3.Distance(point, a + ab * t);
    }

    struct S { public float mean, max; }

    static S Stat(List<float> v)
    {
        if (v == null || v.Count == 0) return new S { mean = -1f, max = -1f };
        return new S { mean = v.Average(), max = v.Max() };
    }

    static string F(Vector3 v)
    {
        return "(" + v.x.ToString("0.000") + ", " + v.y.ToString("0.000") + ", " + v.z.ToString("0.000") + ")";
    }
}
#if false
// reload 205436
#endif

