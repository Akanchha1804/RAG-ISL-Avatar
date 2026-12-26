// Drives the VRM humanoid from a recorded MediaPipe hand clip.
//
// What the data gives us: 21 landmarks per hand in image space, per frame.
// What it does NOT give us: shoulder, elbow, torso. So the hand shape is
// transferred exactly, while the arm is placed by inverse kinematics so the
// wrist lands where the signer's wrist was. Handshape is evidence; arm pose is
// reconstruction.
//
// The hand is oriented by a palm frame (forward = wrist->middle knuckle,
// normal = index knuckle x little knuckle), and every finger bone is aimed at
// the next landmark. Aiming in world space means no per-bone axis tables and
// no chirality bugs: the rotation needed is measured, not assumed.
using System.Collections.Generic;
using UnityEngine;
using UniVRM10;

public class SignSpace
{
    public Vector3 origin;      // body anchor: the upper chest, roughly
    public float forwardOffset; // how far in front of the anchor the hands sit
    public Vector3 right;       // avatar's own right
    public Vector3 up = Vector3.up;
    public Vector3 forward;     // avatar's facing direction
    public float metresPerPixel = 0.0032f;   // hand-size calibration; 3.2 mm/px until measured
    public Vector2 centrePx;
    public float meanGoalDistance;  // shoulder->wrist at the chosen offset, metres

    // The signer's own metres per pixel, taken from the shoulder spacing. Unlike
    // metresPerPixel (which calibrates hand size) this needs no hand at all, so
    // it also works on frames where the detector found nothing.
    public float bodyMetresPerPixel;

    // Body-relative scale. The avatar is not the signer: its arm is 496 mm
    // against the signer's ~484 mm here. A wrist offset from the shoulder is
    // therefore transferred in the proportion of the limb that has to reach it.
    //
    // This was once a per-axis scale - lateral by shoulder-joint spacing, the
    // rest by arm length - on the theory that the avatar's narrower shoulders
    // would otherwise put its hands on the spine. That theory was wrong for
    // this model, and measurably so. Its shoulder JOINTS sit only 208 mm apart
    // while its shoulder MESH is 400 mm across, so the joints are ~65 mm
    // inboard of where a human's are. Dividing by 208/343 shrank every lateral
    // offset to 61%: an inspected bake regressed as avatar_x = 0.65 *
    // signer_x across 11 534 wrist samples, dragging both elbows ~85 mm toward
    // the midline and tucking the forearms into the torso, which is what made
    // the arms read as short. The torso is not actually narrow - its waist is
    // 274 mm across against the signer's ~310 mm - and the arm is the thing
    // that limits where the hand can go, so the transfer is a uniform scale by
    // arm length, nothing more.
    public float reachScale = 1f;     // avatar arm length / signer arm length

    // Measures of the avatar's own body, taken at rest.
    public float avatarShoulderSpacing = 0.2f;
    public float avatarReach = 0.5f;

    // Midpoint of the avatar's two shoulder joints. Hand goals are anchored
    // here rather than on the joint of the arm being posed, because this rig's
    // joints are not where a human's are (see TryArmFromPose).
    public Vector3 shoulderMid;

    // A wrist offset from the shoulder, in the signer's metres, scaled into the
    // avatar's space by the one limb that has to reach it. Uniform, so the
    // shape of the gesture is preserved and only its size changes.
    public Vector3 ArmOffset(Vector3 metres)
    {
        return (right * -metres.x + up * -metres.y + forward * -metres.z) * reachScale;
    }

    public Vector3 WristTarget(Vector3 px)
    {
        return origin
             + forward * forwardOffset
             + right * (-(px.x - centrePx.x) * metresPerPixel)
             + up * (-(px.y - centrePx.y) * metresPerPixel);
    }

    // The same point without the forward term, so calibration can solve for
    // forwardOffset without rebuilding every sample.
    public Vector3 WristOffset(Vector3 px)
    {
        return right * (-(px.x - centrePx.x) * metresPerPixel)
             + up * (-(px.y - centrePx.y) * metresPerPixel);
    }

    // Image space (x right, y down, z away from camera) to world.
    public Vector3 Direction(Vector3 d)
    {
        return right * -d.x + up * -d.y + forward * -d.z;
    }
}

public class HandRig
{
    public bool Left;
    public Transform Hand;
    public Transform[] Thumb, Index, Middle, Ring, Little;
    public Vector3[] ThumbAxis, IndexAxis, MiddleAxis, RingAxis, LittleAxis;
    public Transform UpperArm, LowerArm;

    public Vector3 RestForward;     // world, at rest
    public Vector3 RestNormal;
    public Quaternion RestHandRotation;
    public float WristToKnuckle;    // metres, at rest
    public float Reach;             // shoulder->wrist at full stretch, metres

    // The palm normal used on the previous frame of the current clip, in the
    // signer's own frame. Only used to keep the normal's sign continuous; see
    // ApplyHand. Null whenever the hand has not been measured for a frame, and
    // at the start of every clip.
    public Vector3? LastPalmNormal;

    // A/B switch for the palm-sign continuity rule (see ApplyHand). Kept so the
    // rule can be measured against the handshape evaluator rather than assumed.
    public static bool PalmSignContinuity = true;

    public void ForgetPalmSign()
    {
        LastPalmNormal = null;
    }

    // Each arm bone's own pointing axis in its local space, measured at rest.
    // Aiming this axis is how a measured shoulder->elbow direction becomes a
    // bone rotation without assuming any bone naming convention.
    public Vector3 UpperAxis, LowerAxis;

    public IEnumerable<Transform> Bones()
    {
        if (Hand) yield return Hand;
        foreach (var chain in new[] { Thumb, Index, Middle, Ring, Little })
            if (chain != null) foreach (var b in chain) if (b) yield return b;
    }
}

public class SignRig
{
    readonly Vrm10Instance vrm;
    readonly Dictionary<Transform, Quaternion> restRotation = new Dictionary<Transform, Quaternion>();
    readonly Dictionary<Transform, Vector3> restPosition = new Dictionary<Transform, Vector3>();
    readonly Dictionary<Transform, Quaternion> restWorldRotation = new Dictionary<Transform, Quaternion>();

    public HandRig Left, Right;
    public SignSpace Space;
    public Animator Animator;
    public int FrameCount;
    public float Fps = 25f;

    // How far out the wrist goal is allowed to sit, as a fraction of full arm
    // length. Below 1 so the elbow keeps a visible bend.
    public float MaxReachFraction = 0.92f;

    // Anatomical ceiling on wrist flexion, in degrees. Palmar flexion reaches
    // about 90, and some signs use all of it; the hand's orientation is measured,
    // but the forearm it is attached to is reconstructed, so the two can disagree.
    public float MaxWristFlexion = 90f;

    // Diagnostics: how many hand samples were posed from measured body joints,
    // and how many fell back to invented IK because pose was missing.
    public int PoseArmFrames, IkArmFrames;

    public SignRig(Vrm10Instance instance)
    {
        vrm = instance;
        Animator = instance.GetComponent<Animator>();
        Left = Build(true);
        Right = Build(false);
        Space = BuildSpace();
    }

    Transform Bone(HumanBodyBones bone)
    {
        return vrm && vrm.Humanoid != null ? vrm.Humanoid.GetBoneTransform(bone) : null;
    }

    HandRig Build(bool left)
    {
        var pre = left ? "Left" : "Right";
        HandRig rig = new HandRig
        {
            Left = left,
            Hand = Bone(Parse(pre + "Hand")),
            UpperArm = Bone(Parse(pre + "UpperArm")),
            LowerArm = Bone(Parse(pre + "LowerArm")),
        };
        rig.Thumb = new[] { Bone(Parse(pre + "ThumbProximal")), Bone(Parse(pre + "ThumbIntermediate")), Bone(Parse(pre + "ThumbDistal")) };
        rig.Index = new[] { Bone(Parse(pre + "IndexProximal")), Bone(Parse(pre + "IndexIntermediate")), Bone(Parse(pre + "IndexDistal")) };
        rig.Middle = new[] { Bone(Parse(pre + "MiddleProximal")), Bone(Parse(pre + "MiddleIntermediate")), Bone(Parse(pre + "MiddleDistal")) };
        rig.Ring = new[] { Bone(Parse(pre + "RingProximal")), Bone(Parse(pre + "RingIntermediate")), Bone(Parse(pre + "RingDistal")) };
        rig.Little = new[] { Bone(Parse(pre + "LittleProximal")), Bone(Parse(pre + "LittleIntermediate")), Bone(Parse(pre + "LittleDistal")) };

        if (!rig.Hand || !rig.Index[0] || !rig.Little[0] || !rig.Middle[0]) return null;

        rig.ThumbAxis = CaptureAxes(rig.Thumb);
        rig.IndexAxis = CaptureAxes(rig.Index);
        rig.MiddleAxis = CaptureAxes(rig.Middle);
        rig.RingAxis = CaptureAxes(rig.Ring);
        rig.LittleAxis = CaptureAxes(rig.Little);

        Vector3 restSide;
        PalmFrame(rig.Hand.position, rig.Index[0].position, rig.Middle[0].position, rig.Ring[0].position, rig.Little[0].position,
                  out rig.RestForward, out rig.RestNormal, out restSide);
        rig.RestHandRotation = rig.Hand.rotation;
        rig.WristToKnuckle = Vector3.Distance(rig.Hand.position, rig.Middle[0].position);
        rig.Reach = ArmIK.Reach(rig.UpperArm, rig.LowerArm, rig.Hand);
        rig.UpperAxis = LocalAxis(rig.UpperArm, rig.LowerArm);
        rig.LowerAxis = LocalAxis(rig.LowerArm, rig.Hand);

        foreach (var b in rig.Bones()) Remember(b);
        RememberArms(rig);
        return rig;
    }

    // The bones Apply drives that are not in the hand chain. They have to come
    // back to rest with everything else.
    //
    // The hand's rest frame - RestHandRotation, RestForward, RestNormal - is
    // captured in Build from the pose the avatar happens to be in, and every
    // retargeted wrist rotation is measured from it. Remembering only the hand
    // chain left the previous clip's final arm pose in place, so the next clip
    // measured its wrist roll from a hand still halfway through another sign.
    // A full-corpus bake in one fixed order hid this: it was repeatable, because
    // the order was. Adding one clip to the order moved 270 of 286 clips by up
    // to a degree of wrist roll, and baking a clip on its own (BakeSelected)
    // disagreed with baking it in the corpus.
    void RememberArms(HandRig rig)
    {
        if (rig == null) return;
        Remember(rig.UpperArm);
        Remember(rig.LowerArm);
    }

    void Remember(Transform t)
    {
        if (!t || restRotation.ContainsKey(t)) return;
        restRotation[t] = t.localRotation;
        restPosition[t] = t.position;
        restWorldRotation[t] = t.rotation;
    }

    // Each bone's own pointing axis, in its local space, measured at rest. The
    // distal bone has no child to measure against, so it borrows its parent's
    // direction - the fingers are straight at rest, so that is the same line.
    static Vector3[] CaptureAxes(Transform[] chain)
    {
        var axes = new Vector3[chain.Length];
        if (chain == null) return axes;
        for (var i = 0; i < chain.Length; i++)
        {
            var bone = chain[i];
            if (!bone) continue;
            Vector3 dir;
            if (i + 1 < chain.Length && chain[i + 1]) dir = (chain[i + 1].position - bone.position).normalized;
            else if (i > 0 && chain[i - 1]) dir = (bone.position - chain[i - 1].position).normalized;
            else dir = bone.up;
            axes[i] = Quaternion.Inverse(bone.rotation) * dir;
        }
        return axes;
    }

    // Direction from one named bone to the next, in the first bone's local space.
    // Named bones rather than children, because the forearm's first child is a
    // sleeve helper on this model.
    static Vector3 LocalAxis(Transform from, Transform to)
    {
        if (!from || !to) return Vector3.zero;
        var dir = to.position - from.position;
        return dir.sqrMagnitude > 1e-10f ? Quaternion.Inverse(from.rotation) * dir.normalized : Vector3.zero;
    }

    SignSpace BuildSpace()
    {
        var space = new SignSpace();
        var hips = Bone(HumanBodyBones.Hips);
        var chest = Bone(HumanBodyBones.UpperChest) ?? Bone(HumanBodyBones.Chest) ?? Bone(HumanBodyBones.Spine);

        // Facing direction from the foot, which is the only bone pair that says
        // which way the model looks, and it survives the model root being rotated.
        var foot = Bone(HumanBodyBones.LeftFoot) ?? Bone(HumanBodyBones.RightFoot);
        var toes = Bone(HumanBodyBones.LeftToes) ?? Bone(HumanBodyBones.RightToes);
        var forward = foot && toes ? toes.position - foot.position : Vector3.zero;
        forward.y = 0f;
        if (forward.sqrMagnitude < 1e-6f)
        {
            var head = Bone(HumanBodyBones.Head);
            forward = head ? head.forward : Vector3.forward;
            forward.y = 0f;
        }
        forward.Normalize();

        space.forward = forward;
        space.up = Vector3.up;
        space.right = Vector3.Cross(Vector3.up, forward).normalized;

        var anchor = chest ? chest.position : (hips ? hips.position + Vector3.up * 0.35f : Vector3.zero);
        space.origin = anchor + Vector3.up * 0.03f;
        space.forwardOffset = 0.22f;

        // Rest measurements for the body-relative scales. Taken here because the
        // rig is guaranteed to be in its rest pose while it is being built.
        if (Left?.UpperArm && Right?.UpperArm)
        {
            space.avatarShoulderSpacing = Vector3.Distance(Left.UpperArm.position, Right.UpperArm.position);
            space.shoulderMid = 0.5f * (Left.UpperArm.position + Right.UpperArm.position);
        }
        if (Left != null && Right != null)
            space.avatarReach = 0.5f * (Left.Reach + Right.Reach);

        return space;
    }

    // Mean wrist position and mean hand size over the clip: both are needed
    // before a single frame can be placed.
    public void Calibrate(SignClipData clip)
    {
        AssignHandSides(clip);
        FrameCount = clip.frames.Length;
        Fps = clip.fps > 0f ? clip.fps : 25f;
        PoseArmFrames = 0;
        IkArmFrames = 0;
        // Palm-normal continuity is per clip, never across clips.
        if (Left != null) Left.ForgetPalmSign();
        if (Right != null) Right.ForgetPalmSign();
        // Start both hands in the relaxed, softly curled idle handshape. A
        // hand the detector never sees (or has not seen yet) is still driven
        // by the body pose arm, and without this it kept the VRM T-pose's
        // straight fingers - a flat blade at the end of the forearm. Measured
        // frames overwrite this completely; it is only the fallback hand.
        ApplyRelaxedHand(Left);
        ApplyRelaxedHand(Right);

        var sum = Vector2.zero;
        var count = 0;
        var handPx = 0f;
        var handCount = 0;

        foreach (var frame in clip.frames)
        {
            foreach (var hand in frame.hands)
            {
                if (hand?.landmarks == null || hand.landmarks.Length < 21) continue;
                var w = SignClip.ToPixels(hand.landmarks[0], clip.width, clip.height);
                sum += new Vector2(w.x, w.y);
                count++;
                var mcp = SignClip.ToPixels(hand.landmarks[9], clip.width, clip.height);
                handPx += Vector2.Distance(new Vector2(w.x, w.y), new Vector2(mcp.x, mcp.y));
                handCount++;
            }
        }
        if (count == 0)
        {
            // No hand anywhere in the clip. The body scale still has to be
            // measured, because the pose-only arm path uses it; and the hand
            // scale needs a sane default so nothing divides by zero.
            MeasureBodyScale(clip);
            ChooseForwardOffset(clip);
            return;
        }

        Space.centrePx = sum / count;

        var avatarHand = Left != null ? Left.WristToKnuckle : (Right != null ? Right.WristToKnuckle : 0.075f);
        var signerHand = handCount > 0 ? handPx / handCount : 24f;
        Space.metresPerPixel = signerHand > 0.5f ? Mathf.Clamp(avatarHand / signerHand, 0.0005f, 0.02f) : 0.0032f;

        MeasureBodyScale(clip);
        ChooseForwardOffset(clip);
    }

    // How much bigger or smaller the avatar is than the signer, per axis, from
    // the pose skeleton. Pose world landmarks are in metres, so these are direct
    // ratios and need no calibration; averaging over the clip keeps a single bad
    // frame from changing the whole performance.
    //
    // The same pass measures the signer's metres per pixel from the shoulder
    // spacing, which needs no hands at all - so a frame whose hand detector
    // missed can still place its arm correctly.
    void MeasureBodyScale(SignClipData clip)
    {
        var spacingSum = 0f;
        var spacingCount = 0;
        var spacingPxSum = 0f;
        var spacingPxCount = 0;
        var armSum = 0f;
        var armCount = 0;

        foreach (var frame in clip.frames)
        {
            var pose = frame.pose;
            if (pose?.world == null || pose.world.Length < 25) continue;

            var leftShoulder = pose.world[11];
            var rightShoulder = pose.world[12];
            if (Reliable(leftShoulder) && Reliable(rightShoulder))
            {
                spacingSum += Vector3.Distance(World(leftShoulder), World(rightShoulder));
                spacingCount++;

                if (pose.landmarks != null && pose.landmarks.Length > 16
                    && Reliable(pose.landmarks[11]) && Reliable(pose.landmarks[12]))
                {
                    var a = pose.landmarks[11];
                    var b = pose.landmarks[12];
                    spacingPxSum += Vector2.Distance(new Vector2(a.x * clip.width, a.y * clip.height),
                                                      new Vector2(b.x * clip.width, b.y * clip.height));
                    spacingPxCount++;
                }
            }

            for (var side = 0; side < 2; side++)
            {
                var s = pose.world[side == 0 ? 11 : 12];
                var e = pose.world[side == 0 ? 13 : 14];
                var w = pose.world[side == 0 ? 15 : 16];
                if (!Reliable(s) || !Reliable(e) || !Reliable(w)) continue;
                armSum += Vector3.Distance(World(s), World(e)) + Vector3.Distance(World(e), World(w));
                armCount++;
            }
        }

        if (armCount > 0 && armSum > 1e-3f)
            Space.reachScale = Mathf.Clamp(Space.avatarReach / (armSum / armCount), 0.6f, 1.6f);
        if (spacingPxCount > 0 && spacingPxSum > 1f)
            Space.bodyMetresPerPixel = Mathf.Clamp((spacingSum / spacingCount) / (spacingPxSum / spacingPxCount),
                                                   0.0002f, 0.02f);
    }

    // How far in front of the chest should the hands sit? The clip carries no
    // depth, so this is the one distance we have to invent - and inventing it
    // badly is what makes sign avatars look like they are stretching. Put the
    // *mean* wrist at 60% of the arm's length, which is a comfortable signing
    // distance with a bent elbow; the per-frame clamp keeps the extremes honest.
    void ChooseForwardOffset(SignClipData clip)
    {
        if (Left == null || Right == null) return;

        var offsets = new List<Vector3>();
        var shoulders = new List<Vector3>();
        var reachSum = 0f;
        var reachCount = 0;

        foreach (var frame in clip.frames)
        {
            foreach (var hand in frame.hands)
            {
                if (hand?.landmarks == null || hand.landmarks.Length < 21) continue;
                var side = ResolveSide(hand, frame.pose);
                var rig = string.Equals(side, "Left", System.StringComparison.OrdinalIgnoreCase) ? Left
                        : string.Equals(side, "Right", System.StringComparison.OrdinalIgnoreCase) ? Right : null;
                if (rig == null || !rig.UpperArm) continue;
                var w = SignClip.ToPixels(hand.landmarks[0], clip.width, clip.height);
                offsets.Add(Space.WristOffset(w));
                shoulders.Add(rig.UpperArm.position);
                reachSum += rig.Reach;
                reachCount++;
            }
        }
        if (offsets.Count == 0) return;

        var reach = reachCount > 0 ? reachSum / reachCount : 0.5f;
        // 68% rather than 60%: the avatar's torso is deeper than the signer's, so
        // a wrist at the signer's distance buries the palm in the chest.
        var want = reach * 0.68f;

        // Distance from the shoulder grows with the forward offset, so a plain
        // bisection finds the offset without needing a derivative.
        var lo = 0f;
        var hi = 0.6f;
        var closest = 0f;
        for (var pass = 0; pass < 30; pass++)
        {
            var mid = 0.5f * (lo + hi);
            var total = 0f;
            for (var i = 0; i < offsets.Count; i++)
                total += Vector3.Distance(Space.origin + Space.forward * mid + offsets[i], shoulders[i]);
            var mean = total / offsets.Count;
            closest = mean;
            if (mean > want) hi = mid; else lo = mid;
        }
        Space.forwardOffset = Mathf.Clamp(0.5f * (lo + hi), 0.05f, 0.40f);
        Space.meanGoalDistance = closest;
    }

    // Temporal physical-side resolution. A hand detection is one object for as
    // long as its wrist track is continuous, and two detections visible in the
    // same frame are the two different hands. Linking detections into tracks
    // and resolving each track from its accumulated pose-wrist evidence stops
    // a wrong pose wrist on one or two frames from handing a resting hand to
    // the other arm (the help_me frame-61..65 handoff) before the real hand of
    // that arm appears. A finite same-frame conflict cost lets a confident
    // moving hand settle a weak stationary palm without letting one bad frame
    // flip a long measured track. The resolved side is written to sideHint so
    // every later ResolveSide/BestHand call in the same bake uses it.
    const int TrackMaxGap = 2;
    const float TrackDistBase = 0.06f;
    const float TrackDistStep = 0.06f;
    const float TrackLabelWeight = 0.01f;
    const float TrackConflictPenalty = 0.25f;
    const int TrackSolverPasses = 16;
    // A different hand appearing at a nearby resting spot after a swap can
    // have almost identical wrist coordinates. A visible jump to the opposite
    // pose-resolved side starts a new track; a small pose-wrist wobble on the
    // same still hand (well under this distance) stays linked and is settled
    // by the track's accumulated evidence instead.
    const float TrackSideSplitDist = 0.03f;
    // A real handoff can slip past TrackSideSplitDist when one hand leaves a
    // spot and the other arrives almost on the same wrist coordinates. Only
    // split a sustained tail when both the established prefix and the tail
    // have strong pose-wrist and detector-label agreement; short pose wobble
    // or a detector label that disagrees with pose stays one track.
    const int TrackHandoffMinVotes = 8;
    const float TrackHandoffMinPrefixMargin = 0.15f;
    const float TrackHandoffMinLabelConsensus = 0.9f;

    class HandTrack
    {
        public readonly List<int> frames = new List<int>();
        public readonly List<int> handIndices = new List<int>();
        public int lastFrame;
        public Vector2 lastWrist;
        public string lastPoseSide;
        public string lastLabel;
        public float costLeft;
        public float costRight;
        public int poseVotes;
        public int labelsLeft;
        public int labelsRight;
    }

    struct TrackCandidate
    {
        public float dist;
        public int hand;
        public int track;
    }

    static bool PoseHasWrists(PoseFrameData pose)
    {
        return pose?.landmarks != null && pose.landmarks.Length > 16
            && pose.landmarks[15] != null && pose.landmarks[16] != null;
    }

    // Pure pose-wrist side with the same gate as ResolveSide, or null when the
    // wrists are absent, too far, or too close to tell apart.
    static string PoseSide(HandFrame hand, PoseFrameData pose)
    {
        float dl, dr;
        if (!PoseDistances(hand, pose, out dl, out dr)) return null;
        return dl < dr ? "Left" : "Right";
    }

    static bool PoseDistances(HandFrame hand, PoseFrameData pose, out float dl, out float dr)
    {
        dl = dr = 0f;
        if (hand?.landmarks == null || hand.landmarks.Length < 1) return false;
        if (!PoseHasWrists(pose)) return false;
        var wrist = hand.landmarks[0];
        var left = pose.landmarks[15];
        var right = pose.landmarks[16];
        dl = Mathf.Sqrt(Sq(wrist.x - left.x) + Sq(wrist.y - left.y));
        dr = Mathf.Sqrt(Sq(wrist.x - right.x) + Sq(wrist.y - right.y));
        if (Mathf.Min(dl, dr) > 0.15f) return false;
        if (Mathf.Abs(dl - dr) < 0.015f) return false;
        return true;
    }

    static Vector2 WristOf(HandFrame hand)
    {
        return new Vector2(hand.landmarks[0].x, hand.landmarks[0].y);
    }

    static string TrackRunningSide(HandTrack track)
    {
        var left = track.costLeft + TrackLabelWeight * track.labelsRight;
        var right = track.costRight + TrackLabelWeight * track.labelsLeft;
        if (Mathf.Abs(left - right) <= 1e-9f) return null;
        return left < right ? "Left" : "Right";
    }

    static void AddToTrack(HandTrack track, int fi, int hi, HandFrame hand, PoseFrameData pose)
    {
        track.frames.Add(fi);
        track.handIndices.Add(hi);
        track.lastFrame = fi;
        track.lastWrist = WristOf(hand);
        track.lastPoseSide = PoseSide(hand, pose);
        track.lastLabel = hand.handedness;
        float dl, dr;
        if (PoseDistances(hand, pose, out dl, out dr))
        {
            track.costLeft += dl;
            track.costRight += dr;
            track.poseVotes++;
        }
        if (hand.handedness == "Left") track.labelsLeft++;
        else if (hand.handedness == "Right") track.labelsRight++;
    }

    static void SplitHandoffTails(List<HandTrack> tracks, int[][] owner,
        List<HandFrame>[] handsByFrame, PoseFrame[] frames)
    {
        var baseCount = tracks.Count;
        if (baseCount == 0) return;
        var sidesBefore = new string[baseCount];
        var sideLookup = new List<string>(baseCount + 4);
        for (var ti = 0; ti < baseCount; ti++)
        {
            sidesBefore[ti] = TrackRunningSide(tracks[ti]);
            sideLookup.Add(sidesBefore[ti]);
        }
        for (var ti = 0; ti < baseCount; ti++)
        {
            var track = tracks[ti];
            var count = track.frames.Count;
            if (count < TrackHandoffMinVotes + 1) continue;
            var baseSide = sidesBefore[ti];
            if (baseSide == null) continue;
            var opposite = baseSide == "Left" ? "Right" : "Left";
            var suffixStart = -1;
            var votes = 0;
            for (var idx = count - 1; idx >= 0; idx--)
            {
                var fi = track.frames[idx];
                var hi = track.handIndices[idx];
                var side = PoseSide(handsByFrame[fi][hi], frames[fi].pose);
                if (side == baseSide) break;
                if (side == opposite)
                {
                    votes++;
                    suffixStart = idx;
                }
            }
            if (suffixStart <= 0 || votes < TrackHandoffMinVotes) continue;

            var prefixSupport = 0;
            var prefixMargin = 0f;
            var prefixLeft = 0;
            var prefixRight = 0;
            for (var idx = 0; idx < suffixStart; idx++)
            {
                var fi = track.frames[idx];
                var hi = track.handIndices[idx];
                var hand = handsByFrame[fi][hi];
                if (hand.handedness == "Left") prefixLeft++;
                else if (hand.handedness == "Right") prefixRight++;
                float dl, dr;
                if (!PoseDistances(hand, frames[fi].pose, out dl, out dr)) continue;
                var side = dl < dr ? "Left" : "Right";
                if (side == baseSide)
                {
                    prefixSupport++;
                    prefixMargin += Mathf.Abs(dl - dr);
                }
            }
            if (prefixSupport == 0) continue;
            if (prefixMargin / prefixSupport < TrackHandoffMinPrefixMargin) continue;
            var baseLabels = baseSide == "Left" ? prefixLeft : prefixRight;
            var oppositeLabels = baseSide == "Left" ? prefixRight : prefixLeft;
            if (baseLabels <= oppositeLabels) continue;

            var suffixLeft = 0;
            var suffixRight = 0;
            for (var idx = suffixStart; idx < count; idx++)
            {
                var fi = track.frames[idx];
                var hi = track.handIndices[idx];
                var label = handsByFrame[fi][hi].handedness;
                if (label == "Left") suffixLeft++;
                else if (label == "Right") suffixRight++;
            }
            var labelled = suffixLeft + suffixRight;
            if (labelled == 0) continue;
            var oppositeRaw = opposite == "Left" ? suffixLeft : suffixRight;
            if ((float)oppositeRaw / labelled < TrackHandoffMinLabelConsensus) continue;

            var overlapTotal = 0;
            var overlapSame = 0;
            for (var idx = suffixStart; idx < count; idx++)
            {
                var fi = track.frames[idx];
                var hands = handsByFrame[fi];
                if (hands.Count != 2) continue;
                var hi = track.handIndices[idx];
                var otherHi = 1 - hi;
                if (otherHi < 0 || otherHi >= hands.Count) continue;
                var otherTi = owner[fi][otherHi];
                if (otherTi < 0 || otherTi == ti || otherTi >= sideLookup.Count) continue;
                var otherSide = sideLookup[otherTi];
                if (otherSide == null) continue;
                overlapTotal++;
                if (otherSide == opposite) overlapSame++;
            }
            if (overlapTotal > 0 && overlapSame * 2 >= overlapTotal) continue;

            var prefix = new HandTrack();
            for (var idx = 0; idx < suffixStart; idx++)
            {
                var fi = track.frames[idx];
                var hi = track.handIndices[idx];
                AddToTrack(prefix, fi, hi, handsByFrame[fi][hi], frames[fi].pose);
            }
            var suffix = new HandTrack();
            for (var idx = suffixStart; idx < count; idx++)
            {
                var fi = track.frames[idx];
                var hi = track.handIndices[idx];
                AddToTrack(suffix, fi, hi, handsByFrame[fi][hi], frames[fi].pose);
            }
            tracks[ti] = prefix;
            var newTi = tracks.Count;
            for (var idx = suffixStart; idx < count; idx++)
            {
                owner[track.frames[idx]][track.handIndices[idx]] = newTi;
            }
            tracks.Add(suffix);
            sideLookup.Add(opposite);
        }
    }

    public static void AssignHandSides(SignClipData clip)
    {
        if (clip?.frames == null || clip.frames.Length == 0) return;
        var frames = clip.frames;
        bool posePresent = false;
        for (var i = 0; i < frames.Length; i++)
        {
            if (PoseHasWrists(frames[i].pose)) { posePresent = true; break; }
        }
        if (!posePresent) return;

        var handsByFrame = new List<HandFrame>[frames.Length];
        for (var i = 0; i < frames.Length; i++)
        {
            var valid = new List<HandFrame>();
            if (frames[i].hands != null)
            {
                foreach (var hand in frames[i].hands)
                {
                    if (hand?.landmarks == null || hand.landmarks.Length < 21) continue;
                    if (hand.landmarks[0] == null) continue;
                    hand.sideHint = null;
                    valid.Add(hand);
                }
            }
            handsByFrame[i] = valid;
        }

        var tracks = new List<HandTrack>();
        var active = new List<int>();
        var owner = new int[frames.Length][];
        for (var fi = 0; fi < frames.Length; fi++)
        {
            var hands = handsByFrame[fi];
            owner[fi] = new int[hands.Count];
            for (var hi = 0; hi < owner[fi].Length; hi++) owner[fi][hi] = -1;

            active.RemoveAll(ti => fi - tracks[ti].lastFrame - 1 > TrackMaxGap);
            var candidates = new List<TrackCandidate>();
            for (var hi = 0; hi < hands.Count; hi++)
            {
                var hand = hands[hi];
                var wrist = WristOf(hand);
                var label = hand.handedness;
                var side = PoseSide(hand, frames[fi].pose);
                for (var ai = 0; ai < active.Count; ai++)
                {
                    var ti = active[ai];
                    var track = tracks[ti];
                    var gap = fi - track.lastFrame - 1;
                    if (gap < 0 || gap > TrackMaxGap) continue;
                    var limit = TrackDistBase + TrackDistStep * gap;
                    var dist = Vector2.Distance(wrist, track.lastWrist);
                    if (dist > limit) continue;
                    if (gap > 0)
                    {
                        bool samePose = side != null && side == track.lastPoseSide;
                        bool sameLabel = (label == "Left" || label == "Right")
                            && label == track.lastLabel;
                        if (!samePose && !sameLabel) continue;
                    }
                    var settled = TrackRunningSide(track);
                    if (side != null && settled != null && side != settled
                        && dist > TrackSideSplitDist) continue;
                    candidates.Add(new TrackCandidate { dist = dist, hand = hi, track = ti });
                }
            }
            candidates.Sort((a, b) =>
            {
                var cmp = a.dist.CompareTo(b.dist);
                if (cmp != 0) return cmp;
                cmp = a.hand.CompareTo(b.hand);
                return cmp != 0 ? cmp : a.track.CompareTo(b.track);
            });
            var usedHands = new HashSet<int>();
            var usedTracks = new HashSet<int>();
            foreach (var candidate in candidates)
            {
                if (usedHands.Contains(candidate.hand) || usedTracks.Contains(candidate.track))
                    continue;
                var track = tracks[candidate.track];
                var hand = hands[candidate.hand];
                AddToTrack(track, fi, candidate.hand, hand, frames[fi].pose);
                usedHands.Add(candidate.hand);
                usedTracks.Add(candidate.track);
                owner[fi][candidate.hand] = candidate.track;
            }
            for (var hi = 0; hi < hands.Count; hi++)
            {
                if (usedHands.Contains(hi)) continue;
                var hand = hands[hi];
                var ti = tracks.Count;
                var track = new HandTrack();
                AddToTrack(track, fi, hi, hand, frames[fi].pose);
                tracks.Add(track);
                owner[fi][hi] = ti;
                active.Add(ti);
            }
        }
        if (tracks.Count == 0) return;

        // A clear handoff tail can have slipped into the previous hand's track
        // because both wrists sat within TrackSideSplitDist; split those before
        // counting overlaps and solving sides.
        SplitHandoffTails(tracks, owner, handsByFrame, frames);

        // Pose-wrist costs and detector-label counts were accumulated while
        // linking, matching the Python tracker's running-side gate.

        // Count overlapping two-hand frames per track pair. Two tracks seen
        // together pay a finite conflict cost when assigned the same side.
        var edgeCounts = new Dictionary<int, int>[tracks.Count];
        for (var i = 0; i < edgeCounts.Length; i++) edgeCounts[i] = new Dictionary<int, int>();
        for (var fi = 0; fi < frames.Length; fi++)
        {
            if (handsByFrame[fi].Count != 2) continue;
            var a = owner[fi][0];
            var b = owner[fi][1];
            if (a < 0 || b < 0 || a == b) continue;
            int count;
            edgeCounts[a].TryGetValue(b, out count);
            edgeCounts[a][b] = count + 1;
            edgeCounts[b].TryGetValue(a, out count);
            edgeCounts[b][a] = count + 1;
        }
        var neighbours = new List<int>[tracks.Count];
        var overlaps = new List<int>[tracks.Count];
        for (var i = 0; i < tracks.Count; i++)
        {
            neighbours[i] = new List<int>(edgeCounts[i].Keys);
            overlaps[i] = new List<int>();
            foreach (var entry in neighbours[i])
            {
                overlaps[i].Add(edgeCounts[i][entry]);
            }
        }

        var unaryLeft = new float[tracks.Count];
        var unaryRight = new float[tracks.Count];
        var tied = new bool[tracks.Count];
        var sides = new string[tracks.Count];
        for (var ti = 0; ti < tracks.Count; ti++)
        {
            var track = tracks[ti];
            unaryLeft[ti] = track.costLeft + TrackLabelWeight * track.labelsRight;
            unaryRight[ti] = track.costRight + TrackLabelWeight * track.labelsLeft;
            tied[ti] = Mathf.Abs(unaryLeft[ti] - unaryRight[ti]) <= 1e-9f;
            if (!tied[ti])
                sides[ti] = unaryLeft[ti] < unaryRight[ti] ? "Left" : "Right";
        }

        System.Func<int, string, float> energy = (ti, side) =>
        {
            var total = side == "Left" ? unaryLeft[ti] : unaryRight[ti];
            var list = neighbours[ti];
            var weights = overlaps[ti];
            for (var k = 0; k < list.Count; k++)
            {
                if (sides[list[k]] == side)
                    total += TrackConflictPenalty * weights[k];
            }
            return total;
        };

        // Deterministic coordinate descent. A track only moves when its total
        // cost (measurement plus conflicts) strictly improves, so an already
        // clean clip is a fixed point and the pass is idempotent.
        for (var pass = 0; pass < TrackSolverPasses; pass++)
        {
            var changed = false;
            for (var ti = 0; ti < tracks.Count; ti++)
            {
                if (tied[ti]) continue;
                var current = sides[ti];
                var left = energy(ti, "Left");
                var right = energy(ti, "Right");
                string want;
                if (left < right - 1e-9f) want = "Left";
                else if (right < left - 1e-9f) want = "Right";
                else want = current;
                if (want != null && want != current)
                {
                    sides[ti] = want;
                    changed = true;
                }
            }
            if (!changed) break;
        }

        // Tracks with no preference at all adopt the opposite of a settled
        // neighbour when one exists; otherwise they stay null and later
        // ResolveSide/BestHand calls fall back to per-frame resolution.
        for (var ti = 0; ti < tracks.Count; ti++)
        {
            if (!tied[ti]) continue;
            var left = energy(ti, "Left");
            var right = energy(ti, "Right");
            if (left < right - 1e-9f) sides[ti] = "Left";
            else if (right < left - 1e-9f) sides[ti] = "Right";
        }

        for (var ti = 0; ti < tracks.Count; ti++)
        {
            var side = sides[ti];
            if (side == null) continue;
            var track = tracks[ti];
            for (var e = 0; e < track.frames.Count; e++)
            {
                handsByFrame[track.frames[e]][track.handIndices[e]].sideHint = side;
            }
        }
    }

    // Which arm a detected hand belongs to. The detector's own label is wrong
    // about one hand in four on this corpus, but the body pose knows where each
    // wrist is, so the nearest pose wrist decides - and the label is kept when
    // pose is missing or the two wrists are too close to tell apart.
    public static string ResolveSide(HandFrame hand, PoseFrameData pose)
    {
        // A synthesised frame carries the side it was interpolated for; the pose
        // in that frame cannot arbitrate, because the hand it should match was
        // never detected.
        if (!string.IsNullOrEmpty(hand?.sideHint)) return hand.sideHint;

        var label = hand != null ? hand.handedness : null;
        if (hand?.landmarks == null || hand.landmarks.Length < 1) return label;
        if (pose?.landmarks == null || pose.landmarks.Length < 25) return label;

        var wrist = hand.landmarks[0];
        var left = pose.landmarks[15];
        var right = pose.landmarks[16];
        if (left == null || right == null) return label;

        var dl = Mathf.Sqrt(Sq(wrist.x - left.x) + Sq(wrist.y - left.y));
        var dr = Mathf.Sqrt(Sq(wrist.x - right.x) + Sq(wrist.y - right.y));
        // Wide absolute gate on purpose. This is normalised image distance and
        // the 99.9th percentile of detection-to-nearest-wrist over the corpus is
        // 0.153; at the old 0.08 limit 3.6% of real detections fell through to
        // the detector's label, and that label is wrong about one hand in four.
        // A hand signing away from the body is still a real hand, and the pose
        // still knows which wrist it is nearer.
        if (Mathf.Min(dl, dr) > 0.15f) return label;     // no pose wrist anywhere near
        if (Mathf.Abs(dl - dr) < 0.015f) return label;   // too close to call
        return dl < dr ? "Left" : "Right";
    }

    static float Sq(float v) { return v * v; }

    // The detection to use for one arm on this frame: the one the body pose
    // puts nearest that side's wrist, or the most confident one when the clip
    // has no pose. Returns null when no detection belongs to this side.
    static HandFrame BestHand(HandFrame[] hands, bool left, PoseFrameData pose)
    {
        var want = left ? "Left" : "Right";
        HandFrame best = null;
        var bestKey = float.MaxValue;
        foreach (var h in hands)
        {
            if (h?.landmarks == null || h.landmarks.Length < 21) continue;
            if (!string.Equals(ResolveSide(h, pose), want, System.StringComparison.OrdinalIgnoreCase)) continue;
            var key = ClaimCost(h, left, pose);
            if (key >= bestKey) continue;
            bestKey = key;
            best = h;
        }
        return best;
    }

    // A comparable scalar per frame: metres from this side's pose wrist when
    // there is one, otherwise (1 - confidence). The two are never mixed inside
    // a single call, because all candidates on a frame take the same branch.
    static float ClaimCost(HandFrame hand, bool left, PoseFrameData pose)
    {
        var confidence = hand.handedness_score > 0f ? hand.handedness_score : 1f;
        var w = pose?.landmarks != null && pose.landmarks.Length > 16 ? pose.landmarks[left ? 15 : 16] : null;
        if (w == null) return 1f - confidence;
        var h = hand.landmarks[0];
        return Mathf.Sqrt(Sq(h.x - w.x) + Sq(h.y - w.y));
    }

    // The hand detector is not continuous: over the corpus it returns a hand on
    // 69% of frame-sides, with 578 interior dropouts averaging 5 frames (200 ms),
    // 490 of them 8 frames or shorter. On a dropped frame the arm is still placed
    // from the body pose, but the retarget has no hand orientation to apply, so
    // the hand keeps the shape it had - and the frame after the gap snaps it to
    // the new one. Measured on the baked clips, frames next to a detection edge
    // are 16% of frames and carry 50% of all frame-to-frame jerk (46 deg/frame
    // mean against 9 interior), which is what reads as the avatar shaking.
    //
    // Bridging the short dropouts before retargeting removes the freeze and the
    // snap: the hand carries on between the two real detections. Only gaps up to
    // MaxGapFill are bridged - beyond that the hand has genuinely left the frame
    // or gone to rest, and interpolating half a second of invented motion would
    // be a different lie. Leading and trailing gaps are bridged only when short,
    // for the same reason.
    public const int MaxGapFill = 8;

    public static void FillHandGaps(SignClipData clip)
    {
        FillHandGaps(clip, out _, out _);
    }

    public static void FillHandGaps(SignClipData clip, out bool[] leftPresent, out bool[] rightPresent)
    {
        leftPresent = null;
        rightPresent = null;
        if (clip?.frames == null || clip.frames.Length == 0) return;
        AssignHandSides(clip);
        var frames = clip.frames;

        foreach (var side in new[] { "Left", "Right" })
        {
            var slot = new HandFrame[frames.Length];
            for (var i = 0; i < frames.Length; i++)
            {
                if (frames[i].hands == null) continue;
                // The best claimant, not the first: a frame can hold two
                // detections that both resolve to this side, and taking the
                // first dropped the real hand and handed the arm the other
                // one for a frame - a full-body 70 deg pop measured once per
                // occurrence.
                HandFrame pick = null;
                var bestKey = float.MaxValue;
                foreach (var h in frames[i].hands)
                {
                    if (h?.landmarks == null || h.landmarks.Length < 21) continue;
                    if (!string.Equals(ResolveSide(h, frames[i].pose), side,
                                       System.StringComparison.OrdinalIgnoreCase)) continue;
                    var key = ClaimCost(h, side == "Left", frames[i].pose);
                    if (key >= bestKey) continue;
                    bestKey = key;
                    pick = h;
                }
                slot[i] = pick;
            }

            var first = -1;
            var last = -1;
            for (var i = 0; i < slot.Length; i++)
            {
                if (slot[i] == null) continue;
                if (first < 0) first = i;
                last = i;
            }
            if (first < 0) continue;

            // Interior gaps: interpolate between the last and the next detection.
            for (var i = first + 1; i < last;)
            {
                if (slot[i] != null) { i++; continue; }
                var j = i;
                while (j <= last && slot[j] == null) j++;
                var gap = j - i;
                if (gap <= MaxGapFill)
                {
                    // Frames i-1 and j are the detections either side, so the
                    // parameter runs over the whole span j-(i-1), not just the
                    // missing frames: a one-frame gap must land on the midpoint.
                    var span = j - (i - 1);
                    for (var k = i; k < j; k++)
                        slot[k] = BlendHand(slot[i - 1], slot[j],
                                            (float)(k - (i - 1)) / span, side,
                                            clip.width, clip.height);
                }
                i = j;
            }

            if (first <= MaxGapFill)
                for (var k = 0; k < first; k++)
                    slot[k] = BlendHand(slot[first], slot[first], 1f, side,
                                        clip.width, clip.height);
            if (slot.Length - 1 - last <= MaxGapFill)
                for (var k = last + 1; k < slot.Length; k++)
                    slot[k] = BlendHand(slot[last], slot[last], 1f, side,
                                        clip.width, clip.height);

            // Write back: one hand per side per frame, ours winning.
            for (var i = 0; i < frames.Length; i++)
            {
                if (slot[i] == null) continue;
                var kept = new List<HandFrame>();
                if (frames[i].hands != null)
                    foreach (var h in frames[i].hands)
                    {
                        if (h == null) continue;
                        if (string.Equals(ResolveSide(h, frames[i].pose), side,
                                          System.StringComparison.OrdinalIgnoreCase)) continue;
                        kept.Add(h);
                    }
                kept.Add(slot[i]);
                frames[i].hands = kept.ToArray();
            }

            // Which frames carry this hand after bridging. Used by the baker to
            // ease a hand back in after a gap it was too long to bridge.
            var present = new bool[frames.Length];
            for (var i = 0; i < frames.Length; i++) present[i] = slot[i] != null;
            if (side == "Left") leftPresent = present; else rightPresent = present;
        }
    }

    static readonly int[][] HandChains =
    {
        new[] { 0, 1, 2, 3, 4 },
        new[] { 0, 5, 6, 7, 8 },
        new[] { 0, 9, 10, 11, 12 },
        new[] { 0, 13, 14, 15, 16 },
        new[] { 0, 17, 18, 19, 20 },
    };

    static HandFrame BlendHand(HandFrame a, HandFrame b, float t, string side,
                               float width, float height)
    {
        return new HandFrame
        {
            hand_index = a.hand_index,
            handedness = string.IsNullOrEmpty(a.handedness) ? side : a.handedness,
            handedness_score = a.handedness_score,
            sideHint = side,
            landmarks = BlendHandLandmarks(a.landmarks, b.landmarks, t,
                                           Mathf.Max(1f, width), Mathf.Max(1f, height)),
            // Blend the metric set only when both ends have it. Mixing a metric
            // frame with an image one would swap the source mid-gap, which moves
            // the hand further than the gap did.
            world = a.world != null && b.world != null
                ? BlendHandLandmarks(a.world, b.world, t, 1f, 1f)
                : null,
        };
    }

    // Shape-preserving bridge between two measured hand poses. Lerping the raw
    // landmark coordinates moves every joint along a straight chord: when the
    // hand turns or the fingers curl from one detection to the next, the chords
    // shrink and pass through zero, so a phalanx points backwards for a frame
    // and its baked bone snaps 180 degrees. Instead, interpolate the palm
    // frame's orientation along the shortest arc, each finger's bend angle
    // from its parent segment (never beyond either measured endpoint), and
    // each segment's measured length, then rebuild the landmarks. That keeps a
    // bridge inside the measured handshapes' pose space without folding a
    // finger back on itself or inventing a different sign.
    static LandmarkPoint[] BlendHandLandmarks(LandmarkPoint[] a, LandmarkPoint[] b,
                                              float t, float width, float height)
    {
        if (a == null || b == null) return a ?? b;
        var n = Mathf.Min(a.Length, b.Length);
        if (n < 21) return BlendPoints(a, b, t);
        var va = new Vector3[21];
        var vb = new Vector3[21];
        for (var i = 0; i < 21; i++)
        {
            if (a[i] == null || b[i] == null) return BlendPoints(a, b, t);
            va[i] = new Vector3(a[i].x * width, a[i].y * height, a[i].z * width);
            vb[i] = new Vector3(b[i].x * width, b[i].y * height, b[i].z * width);
        }
        var shape = BlendHandShape(va, vb, t);
        if (shape == null) return BlendPoints(a, b, t);

        var outp = new LandmarkPoint[n];
        for (var i = 0; i < 21; i++)
        {
            outp[i] = new LandmarkPoint
            {
                x = shape[i].x / width,
                y = shape[i].y / height,
                z = shape[i].z / width,
                visibility = Mathf.Lerp(a[i].visibility, b[i].visibility, t),
                presence = Mathf.Lerp(a[i].presence, b[i].presence, t),
            };
        }
        for (var i = 21; i < n; i++)
        {
            var pa = a[i];
            var pb = b[i];
            if (pa == null || pb == null) { outp[i] = pa ?? pb; continue; }
            outp[i] = new LandmarkPoint
            {
                x = Mathf.Lerp(pa.x, pb.x, t),
                y = Mathf.Lerp(pa.y, pb.y, t),
                z = Mathf.Lerp(pa.z, pb.z, t),
                visibility = Mathf.Lerp(pa.visibility, pb.visibility, t),
                presence = Mathf.Lerp(pa.presence, pb.presence, t),
            };
        }
        return outp;
    }

    static Vector3[] BlendHandShape(Vector3[] a, Vector3[] b, float t)
    {
        if (t <= 0f) return (Vector3[])a.Clone();
        if (t >= 1f) return (Vector3[])b.Clone();
        PalmFrame(a[0], a[5], a[9], a[13], a[17], out var fa, out var na, out _);
        PalmFrame(b[0], b[5], b[9], b[13], b[17], out var fb, out var nb, out _);
        if (float.IsNaN(fa.x) || float.IsNaN(fb.x)) return null;

        var qa = Quaternion.LookRotation(fa, na);
        var qb = Quaternion.LookRotation(fb, nb);
        var qbBlend = Quaternion.Dot(qa, qb) < 0f
            ? new Quaternion(-qb.x, -qb.y, -qb.z, -qb.w) : qb;
        var q = Quaternion.Slerp(qa, qbBlend, t);
        var ia = Quaternion.Inverse(qa);
        var ib = Quaternion.Inverse(qb);
        var la = new Vector3[21];
        var lb = new Vector3[21];
        for (var i = 0; i < 21; i++)
        {
            la[i] = ia * (a[i] - a[0]);
            lb[i] = ib * (b[i] - b[0]);
        }

        var wrist = Vector3.Lerp(a[0], b[0], t);
        var outp = new Vector3[21];
        outp[0] = wrist;
        foreach (var chain in HandChains)
        {
            var pos = Vector3.zero;
            var da0 = la[chain[1]] - la[chain[0]];
            var db0 = lb[chain[1]] - lb[chain[0]];
            var prevA = da0.sqrMagnitude > 1e-12f ? da0.normalized : Vector3.forward;
            var prevB = db0.sqrMagnitude > 1e-12f ? db0.normalized : Vector3.forward;
            var prev = SlerpDirection(prevA, prevB, t);
            pos += prev * Mathf.Lerp(da0.magnitude, db0.magnitude, t);
            outp[chain[1]] = wrist + q * pos;
            for (var k = 1; k < chain.Length - 1; k++)
            {
                var aIdx = chain[k];
                var bIdx = chain[k + 1];
                var da = la[bIdx] - la[aIdx];
                var db = lb[bIdx] - lb[aIdx];
                var dirA = da.sqrMagnitude > 1e-12f ? da.normalized : prevA;
                var dirB = db.sqrMagnitude > 1e-12f ? db.normalized : prevB;
                var axisA = BendAxis(prevA, dirA, out var angleA);
                var axisB = BendAxis(prevB, dirB, out var angleB);
                Vector3 axis;
                if (axisA == Vector3.zero && axisB == Vector3.zero) axis = FallbackAxis(prev);
                else if (axisA == Vector3.zero) axis = axisB;
                else if (axisB == Vector3.zero) axis = axisA;
                else axis = SlerpDirection(axisA, axisB, t);
                axis = axis - prev * Vector3.Dot(axis, prev);
                if (axis.sqrMagnitude < 1e-8f) axis = FallbackAxis(prev);
                else axis.Normalize();
                var angle = Mathf.Lerp(angleA, angleB, t) * Mathf.Rad2Deg;
                var dir = Quaternion.AngleAxis(angle, axis) * prev;
                pos += dir * Mathf.Lerp(da.magnitude, db.magnitude, t);
                outp[bIdx] = wrist + q * pos;
                prevA = dirA;
                prevB = dirB;
                prev = dir;
            }
        }
        return outp;
    }

    static Vector3 BendAxis(Vector3 parentDir, Vector3 dir, out float angle)
    {
        angle = Mathf.Acos(Mathf.Clamp(Vector3.Dot(parentDir, dir), -1f, 1f));
        var axis = Vector3.Cross(parentDir, dir);
        var mag = axis.magnitude;
        if (mag < 1e-5f) return Vector3.zero;
        return axis / mag;
    }

    static Vector3 FallbackAxis(Vector3 dir)
    {
        var axis = Vector3.Cross(dir, Vector3.right);
        if (axis.sqrMagnitude < 1e-6f) axis = Vector3.Cross(dir, Vector3.up);
        return axis.normalized;
    }

    static Vector3 SlerpDirection(Vector3 a, Vector3 b, float t)
    {
        var la = a.magnitude;
        var lb = b.magnitude;
        if (la < 1e-8f) return lb > 1e-8f ? b / lb : Vector3.up;
        if (lb < 1e-8f) return a / la;
        var ua = a / la;
        var ub = b / lb;
        var dot = Mathf.Clamp(Vector3.Dot(ua, ub), -1f, 1f);
        if (dot > 0.9995f) return Vector3.Lerp(ua, ub, t).normalized;
        if (dot < -0.9995f)
        {
            var axis = Vector3.Cross(ua, Mathf.Abs(ua.x) < 0.9f ? Vector3.right : Vector3.up);
            if (axis.sqrMagnitude < 1e-8f) axis = Vector3.Cross(ua, Vector3.forward);
            return Quaternion.AngleAxis(180f * t, axis.normalized) * ua;
        }
        var theta = Mathf.Acos(dot);
        var sin = Mathf.Sin(theta);
        return (ua * (Mathf.Sin((1f - t) * theta) / sin)
              + ub * (Mathf.Sin(t * theta) / sin)).normalized;
    }

    static LandmarkPoint[] BlendPoints(LandmarkPoint[] a, LandmarkPoint[] b, float t)
    {
        if (a == null || b == null) return a ?? b;
        var n = Mathf.Min(a.Length, b.Length);
        var outp = new LandmarkPoint[n];
        for (var i = 0; i < n; i++)
        {
            var pa = a[i];
            var pb = b[i];
            if (pa == null || pb == null) { outp[i] = pa ?? pb; continue; }
            outp[i] = new LandmarkPoint
            {
                x = Mathf.Lerp(pa.x, pb.x, t),
                y = Mathf.Lerp(pa.y, pb.y, t),
                z = Mathf.Lerp(pa.z, pb.z, t),
                visibility = Mathf.Lerp(pa.visibility, pb.visibility, t),
                presence = Mathf.Lerp(pa.presence, pb.presence, t),
            };
        }
        return outp;
    }


    // Single entry point for retargeted playback and baking. It keeps the
    // same measured wrist and reviewed gesture constraints in the editor,
    // direct Unity player and WebGL's offline-generated animation payload.
    public void ApplyFrame(int index, SignClipData clip)
    {
        if (clip?.frames == null || index < 0 || index >= clip.frames.Length) return;
        Apply(clip.frames[index], clip);
        ApplyMotionQuality(index, clip);
        ApplyReviewedGestures(index, clip);
    }

    public void Apply(PoseFrame frame, SignClipData clip)
    {
        if (frame == null) return;

        var posedLeft = false;
        var posedRight = false;

        if (frame.hands != null)
        {
            // Exactly one detection per arm. Two detections can claim the same
            // rig - the same physical hand reported twice, or a stray detection
            // whose label disagrees with the body pose - and applying both in
            // array order let the last one win, which alternated frame to frame.
            // Pick by proximity to that side's pose wrist, or by detector
            // confidence when the clip has no pose.
            var bestLeft = BestHand(frame.hands, true, frame.pose);
            var bestRight = BestHand(frame.hands, false, frame.pose);
            if (bestLeft != null)
            {
                ApplyHand(Left, bestLeft, clip, frame);
                posedLeft = true;
            }
            else if (Left != null)
            {
                // The palm-sign memory only means anything about a hand that is
                // being measured. Carrying it across a dropout compares a fresh
                // normal against one from up to a second ago, when the hand may
                // well have turned over while it was out of sight - and then the
                // wrong sign is locked in for the rest of the clip.
                Left.ForgetPalmSign();
            }
            if (bestRight != null)
            {
                ApplyHand(Right, bestRight, clip, frame);
                posedRight = true;
            }
            else if (Right != null)
            {
                Right.ForgetPalmSign();
            }
        }

        // The hand detector drops a hand for long stretches - 21 of this clip's
        // 71 frames have only one - and an arm left where it was hangs in
        // mid-air while the other one moves. The body pose still knows where that
        // wrist is, so the arm is placed from the pose alone and the hand simply
        // keeps the shape it last had.
        if (!posedLeft) PoseArmOnly(Left, frame.pose, clip);
        if (!posedRight) PoseArmOnly(Right, frame.pose, clip);
    }


    // A reusable, source-reviewed gesture constraint. The clip supplies the
    // timing of a palm-supported thumbs-up and any preceding/following chest
    // gesture. No sentence-name matching or copied animation is involved.
    public void ApplyReviewedGestures(int frame, SignClipData clip)
    {
        if (Left == null || Right == null || clip == null) return;
        if (clip.reviewed_support_gestures != null)
            foreach (var gesture in clip.reviewed_support_gestures)
                if (gesture != null) ApplySupportGesture(frame, clip, gesture);
        if (clip.reviewed_palm_contacts != null)
            foreach (var contact in clip.reviewed_palm_contacts)
                if (contact != null) ApplyPalmsTogether(frame, clip, contact);
        if (clip.reviewed_directional_gestures != null)
            foreach (var gesture in clip.reviewed_directional_gestures)
                if (gesture != null) ApplyDirectionalGesture(frame, gesture);
        if (clip.reviewed_thumbs_up != null)
            foreach (var thumbs in clip.reviewed_thumbs_up)
                if (thumbs != null) ApplyReviewedThumbsUp(frame, clip, thumbs);
        if (clip.reviewed_finger_extensions != null)
            foreach (var extension in clip.reviewed_finger_extensions)
                if (extension != null) ApplyReviewedFingerExtension(frame, extension);
        if (clip.reviewed_pinch_gestures != null)
            foreach (var pinch in clip.reviewed_pinch_gestures)
                if (pinch != null) ApplyReviewedPinch(frame, pinch);
        if (clip.reviewed_fingertip_targets != null)
            foreach (var target in clip.reviewed_fingertip_targets)
                if (target != null)
                {
                    ApplyReviewedFingertipTarget(frame, target);
                    RefineReviewedHand(frame, target);
                }
    }

    // Distribute pronation across the forearm rather than twisting the wrist
    // skin by the entire measured roll. This exactly preserves wrist position,
    // global hand rotation and finger positions. Opt-in reviewed targets only.
    void RefineReviewedHand(int frame, ReviewedFingertipTarget target)
    {
        var rig = target.left ? Left : Right;
        if (rig == null || !rig.Hand || !rig.LowerArm) return;
        if (target.forearm_roll > 0f)
        {
            var axis = rig.Hand.localPosition.normalized;
            if (axis.sqrMagnitude > 0.5f)
            {
                var delta = rig.Hand.localRotation * Quaternion.Inverse(restRotation[rig.Hand]);
                float angle = Mathf.DeltaAngle(0f, 2f * Mathf.Atan2(Vector3.Dot(new Vector3(delta.x, delta.y, delta.z), axis), delta.w) * Mathf.Rad2Deg);
                var roll = Quaternion.AngleAxis(Mathf.Clamp(angle * target.forearm_roll, -80f, 80f), axis);
                rig.LowerArm.localRotation *= roll;
                rig.Hand.localRotation = Quaternion.Inverse(roll) * rig.Hand.localRotation;
            }
        }
        float weight = ReviewedWeight(frame, target.phase);
        if (weight <= 0f) return;
        if (target.gather_scale > 0f && target.gather_scale < 1f)
        {
            var chains = new[] {rig.Index, rig.Middle, rig.Ring, rig.Little};
            var axes = new[] {rig.IndexAxis, rig.MiddleAxis, rig.RingAxis, rig.LittleAxis};
            var ratios = new[] {1.17f, 1.10f, 1.07f, 1.05f};
            var caps = new[] {9f, 12f, 20f, 26f};
            var tips = new Vector3[4];
            for (int i = 0; i < 4; i++) tips[i] = PadTip(chains[i], axes[i], ratios[i]);
            var center = Vector3.Lerp(tips[0], tips[1], 0.55f);
            for (int i = 0; i < 4; i++)
            {
                var bone = chains[i][0];
                var desired = Vector3.Lerp(tips[i], center, (1f - target.gather_scale) * weight);
                var from = tips[i] - bone.position;
                var to = desired - bone.position;
                if (from.sqrMagnitude < 1e-8f || to.sqrMagnitude < 1e-8f) continue;
                bone.rotation = Quaternion.RotateTowards(Quaternion.identity, Quaternion.FromToRotation(from,to), caps[i]*weight) * bone.rotation;
            }
        }
        // Share thumb opposition with its two distal joints. Preserve the pad
        // target while relieving the fold at the base of the thumb.
        if (target.thumb_base_scale > 0f && target.thumb_base_scale < 1f)
        {
            var goal = PadTip(rig.Thumb, rig.ThumbAxis, 0.79f);
            var old = new Quaternion[3];
            for (int i=0;i<3;i++) old[i]=rig.Thumb[i].localRotation;
            rig.Thumb[0].localRotation=Quaternion.Slerp(old[0],restRotation[rig.Thumb[0]],(1f-target.thumb_base_scale)*weight);
            for (int iter=0;iter<8;iter++)
            {
                for (int i=2;i>=1;i--)
                {
                    var bone=rig.Thumb[i];
                    var from=PadTip(rig.Thumb,rig.ThumbAxis,0.79f)-bone.position;
                    var to=goal-bone.position;
                    if (from.sqrMagnitude<1e-8f || to.sqrMagnitude<1e-8f) continue;
                    bone.rotation=Quaternion.RotateTowards(Quaternion.identity,Quaternion.FromToRotation(from,to),15f)*bone.rotation;
                    bone.localRotation=Quaternion.RotateTowards(old[i],bone.localRotation,35f);
                }
                if (Vector3.Distance(PadTip(rig.Thumb,rig.ThumbAxis,0.79f),goal)<0.002f) break;
            }
            if (Vector3.Distance(PadTip(rig.Thumb,rig.ThumbAxis,0.79f),goal)>0.006f)
                for (int i=0;i<3;i++) rig.Thumb[i].localRotation=old[i];
        }
    }

    // Source-reviewed near-mouth contact. Move the measured, curled hand as a
    // unit using its actual rig pad locations rather than flattening depth or
    // inventing a new finger pose. The clip specifies the contact phase.
    void ApplyReviewedFingertipTarget(int frame, ReviewedFingertipTarget target)
    {
        float weight = ReviewedWeight(frame, target.phase);
        if (weight <= 0f || target.target != "mouth") return;
        var rig = target.left ? Left : Right;
        var head = Bone(HumanBodyBones.Head);
        if (rig == null || !head) return;
        // Offsets measured from the current avatar mouth morph geometry,
        // plus positive front clearance to avoid pushing pads into the face.
        var goal = head.position + Space.up * target.up + Space.forward * target.forward
                   + Space.right * target.lateral;
        // In the source FOOD pose, the thumb meets the gathered fingertips,
        // rather than staying separated as an open C. Fit its pad using bounded
        // rotations, preserving the recovered four-finger curl and palm frame.
        var indexTip = PadTip(rig.Index, rig.IndexAxis, 1.17f);
        var middleTip = PadTip(rig.Middle, rig.MiddleAxis, 1.10f);
        var thumbBefore = PadTip(rig.Thumb, rig.ThumbAxis, 0.79f);
        var gather = Vector3.Lerp(indexTip, middleTip, 0.32f);
        var thumbGoal = Vector3.MoveTowards(gather, thumbBefore, 0.006f);
        var oldThumb = new Quaternion[3];
        for (int j = 0; j < 3; j++) oldThumb[j] = rig.Thumb[j].localRotation;
        var limits = new[] { 40f, 45f, 30f };
        for (int iter = 0; iter < 10; iter++)
        {
            for (int j = 2; j >= 0; j--)
            {
                var b = rig.Thumb[j];
                var from = PadTip(rig.Thumb, rig.ThumbAxis, 0.79f) - b.position;
                var to = thumbGoal - b.position;
                if (from.sqrMagnitude < 1e-8f || to.sqrMagnitude < 1e-8f) continue;
                var q = Quaternion.FromToRotation(from, to);
                b.rotation = Quaternion.RotateTowards(Quaternion.identity, q, 12f) * b.rotation;
                b.localRotation = Quaternion.RotateTowards(oldThumb[j], b.localRotation, limits[j]);
            }
            if (Vector3.Distance(PadTip(rig.Thumb, rig.ThumbAxis, 0.79f), thumbGoal) < 0.003f) break;
        }
        if (Vector3.Distance(PadTip(rig.Thumb, rig.ThumbAxis, 0.79f), thumbGoal) < Vector3.Distance(thumbBefore, thumbGoal))
            for (int j = 0; j < 3; j++) rig.Thumb[j].localRotation = Quaternion.Slerp(oldThumb[j], rig.Thumb[j].localRotation, weight);
        else
            for (int j = 0; j < 3; j++) rig.Thumb[j].localRotation = oldThumb[j];
        var center = (PadTip(rig.Index, rig.IndexAxis, 1.17f)
                    + PadTip(rig.Middle, rig.MiddleAxis, 1.10f)
                    + PadTip(rig.Ring, rig.RingAxis, 1.07f)
                    + PadTip(rig.Little, rig.LittleAxis, 1.05f)
                    + PadTip(rig.Thumb, rig.ThumbAxis, 0.79f)) / 5f;
        MoveReviewedWrist(rig, rig.Hand.position + (goal - center) * weight);
    }

    // Restore the spatial meaning of a reviewed deictic sign, rather than
    // merely matching its projected finger angles. Metadata is added only
    // after checking the exact source video; no word names drive behavior.
    void ApplyDirectionalGesture(int frame, ReviewedDirectionalGesture gesture)
    {
        float weight = ReviewedWeight(frame, gesture.phase);
        if (weight <= 0f) return;
        var rig = gesture.left ? Left : Right;
        if (rig == null) return;
        var across = (Left.UpperArm.position - Right.UpperArm.position).normalized;
        var medial = rig.Left ? -across : across;
        var direction = (Space.forward * gesture.forward + Space.up * gesture.up
                         + medial * gesture.medial).normalized;
        if (direction.sqrMagnitude < 0.5f) return;
        var before = new Dictionary<Transform, Quaternion>();
        foreach (var bone in rig.Bones()) before[bone] = bone.localRotation;
        var wristBefore = rig.Hand.position;
        // Thumb side up for a forward or self-pointing hand. The secondary
        // vector must not be collinear with the finger axis.
        var secondary = Vector3.ProjectOnPlane(Space.up, direction).normalized;
        if (secondary.sqrMagnitude < 0.5f) secondary = medial;
        var pose = ReviewedHandFrame(rig, direction, secondary, true);
        bool thumbSelf = gesture.target == "chest_thumb";
        BlendReviewedShape(rig, pose, true, 1f, thumbSelf ? 1f : 0f);
        if (!thumbSelf)
        {
            // Extend index only; the other digits stay naturally curled.
            for (int j = 0; j < rig.Index.Length; j++)
            {
                var bone = rig.Index[j];
                if (!bone) continue;
                bone.localRotation = restRotation[bone];
                AimBone(bone, rig.IndexAxis[j], direction);
            }
            FoldThumbAgainstFist(rig);
        }

        // Position the wrist using a body-relative target instead of
        // trusting ambiguous single-view depth. The target is data-driven and
        // the original motion still controls the entrance/exit and phase.
        Vector3 goal = wristBefore;
        var chest = Space.origin + Space.forward * 0.125f - Space.up * 0.035f;
        if (gesture.target == "chest_index")
        {
            var tip = PadTip(rig.Index, rig.IndexAxis, 1.17f);
            goal += chest - tip;
        }
        else if (thumbSelf)
        {
            // The source uses an upright thumb against the upper chest,
            // not an index pointing at the viewer.
            var palm = PalmCenter(rig);
            goal += chest + Space.forward * 0.018f - palm;
        }
        else if (gesture.target == "viewer")
        {
            // Source-reviewed outward point: guide the observed wrist into
            // actual signing space in front of the torso while retaining
            // the original lateral and vertical coordinates.
            var depth = Vector3.Dot(goal - Space.origin, Space.forward);
            goal += Space.forward * Mathf.Max(0f, 0.33f - depth);
        }
        foreach (var bone in rig.Bones()) bone.localRotation = Quaternion.Slerp(before[bone], bone.localRotation, weight);
        MoveReviewedWrist(rig, Vector3.Lerp(wristBefore, goal, weight));
    }

    // The visible thumb of a pointing hand rests against the curled
    // middle finger instead of extending sideways. This is only used on
    // explicitly reviewed directional phases.
    void FoldThumbAgainstFist(HandRig rig)
    {
        if (rig?.Thumb == null || rig.Thumb.Length != 3 || !rig.Middle[1]) return;
        var across = Vector3.ProjectOnPlane(rig.Index[0].position - rig.Little[0].position,
            (rig.Hand.rotation * Quaternion.Inverse(rig.RestHandRotation)) * rig.RestForward).normalized;
        var palm = (rig.Hand.rotation * Quaternion.Inverse(rig.RestHandRotation)) * -Space.up;
        var goal = rig.Middle[1].position + across * 0.011f + palm.normalized * 0.008f;
        var saved = new Quaternion[3];
        for (int j = 0; j < 3; ++j) saved[j] = rig.Thumb[j].localRotation;
        var initial = Vector3.Distance(PadTip(rig.Thumb, rig.ThumbAxis, 0.79f), goal);
        var limit = new[] { 42f, 45f, 32f };
        for (int iter = 0; iter < 7; ++iter)
        {
            for (int j = 0; j < 3; ++j)
            {
                var b = rig.Thumb[j];
                var from = PadTip(rig.Thumb, rig.ThumbAxis, 0.79f) - b.position;
                var to = goal - b.position;
                if (from.sqrMagnitude < 1e-8f || to.sqrMagnitude < 1e-8f) continue;
                var delta = Quaternion.FromToRotation(from, to);
                b.rotation = Quaternion.RotateTowards(Quaternion.identity, delta, 15f) * b.rotation;
                b.localRotation = Quaternion.RotateTowards(saved[j], b.localRotation, limit[j]);
            }
            if (Vector3.Distance(PadTip(rig.Thumb, rig.ThumbAxis, 0.79f), goal) < 0.006f) break;
        }
        if (Vector3.Distance(PadTip(rig.Thumb, rig.ThumbAxis, 0.79f), goal) >= initial)
            for (int j = 0; j < 3; ++j) rig.Thumb[j].localRotation = saved[j];
    }

    // Both hands make one source-reviewed thumbs-up handshape. Keep the
    // wrist trajectory from body pose but stop one hand dropping into
    // unrelated finger shapes when the detector loses or mirrors it.
    void ApplyReviewedThumbsUp(int frame, SignClipData clip, ReviewedThumbsUpGesture gesture)
    {
        var weight = ReviewedWeight(frame, gesture.phase);
        if (weight <= 0f) return;
        var across = (Left.UpperArm.position - Right.UpperArm.position).normalized;
        foreach (var rig in new[] { Left, Right })
        {
            if (rig == null || (rig.Left ? !gesture.left : !gesture.right)) continue;
            var medial = rig.Left ? -across : across;
            var direction = (medial * gesture.medial + Space.forward * gesture.forward
                             + Space.up * gesture.up).normalized;
            if (direction.sqrMagnitude < 0.5f) continue;
            var sourceWrist = rig.Hand.position;
            // Independent body landmarks still describe the raised wrist
            // even when the close/occluded hand itself was not detected.
            SmoothReviewedWrist(rig, clip, frame);
            MoveReviewedWrist(rig, Vector3.Lerp(sourceWrist, rig.Hand.position, weight));
            var thumbUp = Vector3.ProjectOnPlane(Space.up, direction).normalized;
            if (thumbUp.sqrMagnitude < .5f) thumbUp = Space.up;
            var desired = ReviewedHandFrame(rig, direction, thumbUp, true);
            BlendReviewedShape(rig, desired, true, weight, 1f);
        }
    }

    // A video-reviewed open, close-together finger phase. Preserve the
    // measured hand orientation, thumb, and arm; correct only four digits.
    void ApplyReviewedFingerExtension(int frame, ReviewedFingerExtension gesture)
    {
        var weight = ReviewedWeight(frame, gesture.phase);
        if (weight <= 0f) return;
        var rig = gesture.left ? Left : Right;
        if (rig == null) return;
        var wrist = rig.Hand.localRotation;
        var thumb = new Quaternion[rig.Thumb.Length];
        for (int i = 0; i < rig.Thumb.Length; i++) thumb[i] = rig.Thumb[i].localRotation;
        BlendReviewedShape(rig, rig.Hand.rotation, false, weight, 1f, true);
        rig.Hand.localRotation = wrist;
        for (int i = 0; i < rig.Thumb.Length; i++) rig.Thumb[i].localRotation = thumb[i];
    }

    // Source-reviewed thumb-index circle. Three other digits remain extended;
    // orient the volar palm toward the viewer, not along a noisy landmark normal.
    // The directional coefficients are from the visibly held reference pose,
    // in anatomical up/medial/forward coordinates, not a word-name lookup.
    void ApplyReviewedPinch(int frame, ReviewedPinchGesture gesture)
    {
        var weight = gesture.span_clip ? 1f : ReviewedWeight(frame, gesture.phase);
        if (weight <= 0f) return;
        var rig = gesture.left ? Left : Right;
        if (rig == null) return;
        var across = (Left.UpperArm.position - Right.UpperArm.position).normalized;
        var medial = rig.Left ? -across : across;
        var up = Space.up;
        var front = Space.forward;
        var before = new Dictionary<Transform, Quaternion>();
        foreach (var b in rig.Bones()) before[b] = b.localRotation;
        // The reference shows an upright hand, with the palm largely visible.
        var axis = (up + medial * 0.045f + front * 0.035f).normalized;
        var palm = (front - medial * 0.12f).normalized;
        rig.Hand.rotation = ReviewedHandFrame(rig, axis, palm, false);
        foreach (var chain in new[] { rig.Thumb, rig.Index, rig.Middle, rig.Ring, rig.Little })
            foreach (var b in chain) if (b) b.localRotation = restRotation[b];
        Vector3 Direction(float m, float u, float f) => (medial*m + up*u + front*f).normalized;
        var chains = new[] { rig.Middle, rig.Ring, rig.Little };
        var axes = new[] { rig.MiddleAxis, rig.RingAxis, rig.LittleAxis };
        float closing = gesture.close_extended != null && gesture.close_extended.Length == 2
            ? Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(gesture.close_extended[0], gesture.close_extended[1], frame)) : 0f;
        for (int d = 0; d < chains.Length; d++)
            for (int i = 0; i < 3; i++)
            {
                var openDir = Direction(0.08f - 0.08f*d, 1f, 0.12f + 0.035f*i);
                // In the reference, the three extended fingers relax/curl as
                // the hand drops, while the thumb-index circle faces forward.
                var closeDir = i == 0 ? Direction(-0.03f*d, 0.65f, 0.76f)
                    : i == 1 ? Direction(-0.04f*d, -0.4f, 0.91f)
                    : Direction(-0.05f*d, -0.93f, 0.35f);
                AimBone(chains[d][i], axes[d][i], Vector3.Slerp(openDir, closeDir, closing).normalized);
            }
        AimBone(rig.Index[0], rig.IndexAxis[0], Direction(0.48f, 0.75f, 0.46f));
        AimBone(rig.Index[1], rig.IndexAxis[1], Direction(0.77f, -0.20f, 0.61f));
        AimBone(rig.Index[2], rig.IndexAxis[2], Direction(0.72f, -0.56f, 0.41f));
        AimBone(rig.Thumb[0], rig.ThumbAxis[0], Direction(0.54f, 0.84f, 0.10f));
        AimBone(rig.Thumb[1], rig.ThumbAxis[1], Direction(0.63f, 0.75f, 0.20f));
        AimBone(rig.Thumb[2], rig.ThumbAxis[2], Direction(0.66f, 0.72f, 0.22f));
        // Bridge the small retargeting-size mismatch at the visible tip contact.
        // Bound each joint around its reference pose; do not collapse the circle.
        var thumbBefore = new Quaternion[3];
        for (int j = 0; j < 3; j++) thumbBefore[j] = rig.Thumb[j].localRotation;
        var indexTip = PadTip(rig.Index, rig.IndexAxis, 1.17f);
        var thumbTip = PadTip(rig.Thumb, rig.ThumbAxis, 0.79f);
        var clearance = Mathf.Clamp(rig.WristToKnuckle * 0.065f, 0.004f, 0.006f);
        var goal = indexTip + (thumbTip - indexTip).normalized * clearance;
        var bounds = new[] { 38f, 38f, 34f };
        for (int pass = 0; pass < 14; pass++)
        {
            for (int j = 2; j >= 0; j--)
            {
                var b = rig.Thumb[j];
                var from = PadTip(rig.Thumb, rig.ThumbAxis, 0.79f) - b.position;
                var to = goal - b.position;
                if (from.sqrMagnitude < 1e-8f || to.sqrMagnitude < 1e-8f) continue;
                b.rotation = Quaternion.RotateTowards(Quaternion.identity, Quaternion.FromToRotation(from,to), 12f) * b.rotation;
                b.localRotation = Quaternion.RotateTowards(thumbBefore[j], b.localRotation, bounds[j]);
            }
            if (Vector3.Distance(PadTip(rig.Thumb, rig.ThumbAxis, 0.79f), goal) < 0.002f) break;
        }
        if (weight >= 0.999f)
            Debug.Log("[ReviewedPinch] frame " + frame + " tip gap=" + Vector3.Distance(indexTip, PadTip(rig.Thumb, rig.ThumbAxis, 0.79f)).ToString("F4"));
        foreach (var b in rig.Bones()) b.localRotation = Quaternion.Slerp(before[b], b.localRotation, weight);
    }

    void ApplySupportGesture(int frame, SignClipData clip, ReviewedSupportGesture gesture)
    {
        float contact = ReviewedWeight(frame, gesture.contact);
        float open = ReviewedWeight(frame, gesture.open);
        float fist = ReviewedWeight(frame, gesture.fist);
        var across = (Left.UpperArm.position - Right.UpperArm.position).normalized;
        var up = Space.up;
        var front = Space.forward;

        if (InReviewedRange(frame, gesture.smooth_left)) SmoothReviewedWrist(Left, clip, frame);
        if (InReviewedRange(frame, gesture.smooth_right)) SmoothReviewedWrist(Right, clip, frame);
        GuideReviewedWristSide(Left, across, open, 0.025f);
        var settle = ReviewedWeight(frame, gesture.settle);
        GuideReviewedWristSide(Left, across, settle, 0.025f);
        GuideReviewedWristSide(Right, -across, settle, 0.035f);

        var lForward = (-across * 0.86f + front * 0.50f).normalized;
        var rForward = (across * 0.90f + up * 0.21f + front * 0.38f).normalized;
        var chestForward = (up * 0.50f + across * 0.84f + front * 0.17f).normalized;
        float chestMix = 0f;
        if (gesture.chest_mix != null && gesture.chest_mix.Length == 2)
        {
            chestMix = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(gesture.chest_mix[0], gesture.chest_mix[1], frame));
            if (gesture.chest_before) chestMix = 1f - chestMix;
        }
        if (open > 0f)
            BlendReviewedShape(Left, ReviewedHandFrame(Left, lForward, up, false), false, open);
        if (fist > 0f)
        {
            var forward = Vector3.Slerp(rForward, chestForward, chestMix);
            BlendReviewedShape(Right, ReviewedHandFrame(Right, forward, up, true), true, fist, gesture.support_thumb_tucked ? 0f : 1f - chestMix);
        }

        var openRight = ReviewedWeight(frame, gesture.right_open);
        if (openRight > 0f) BlendReviewedShape(Right, ReviewedOpenRotation(frame, gesture, across), false, openRight);

        if (contact > 0f)
        {
            var leftPalm = Vector3.Lerp(Left.Hand.position,
                (Left.Index[0].position + Left.Middle[0].position + Left.Ring[0].position + Left.Little[0].position) * 0.25f, 0.67f);
            var rightBottom = Vector3.Lerp(Right.Little[0].position, Right.Little[1].position, 0.35f);
            var goal = Right.Hand.position + (leftPalm + up * 0.024f - rightBottom) * contact;
            MoveReviewedWrist(Right, goal);
            if (contact >= 0.999f)
                Debug.Log("[ReviewedContact] frame " + frame + " residual="
                    + Vector3.Distance(leftPalm + up * 0.024f,
                    Vector3.Lerp(Right.Little[0].position, Right.Little[1].position, 0.35f)).ToString("F4"));
        }

        var chestGuide = ReviewedWeight(frame, gesture.chest_guide);
        if (chestGuide > 0f)
        {
            var current = Right.Hand.position;
            var ownSide = -across;
            float lateral = Vector3.Dot(current - Space.shoulderMid, ownSide);
            var goal = current + ownSide * Mathf.Max(0f, 0.040f - lateral) * chestGuide;
            goal -= front * (0.045f * chestGuide * chestMix);
            MoveReviewedWrist(Right, goal);
        }
    }

    // A reusable second contact primitive: opposed, flat hands at prayer
    // position. Match palm surfaces, rather than treating their wrists
    // independently or forcing a supported-fist shape onto this gesture.
    void ApplyPalmsTogether(int frame, SignClipData clip, ReviewedPalmContact contact)
    {
        var weight = ReviewedWeight(frame, contact.phase);
        if (weight <= 0f) return;
        var across = (Left.UpperArm.position - Right.UpperArm.position).normalized;
        var fingers = (Space.up + Space.forward * (contact.aligned_digits ? -0.14f : 0.08f)).normalized;
        SmoothReviewedWrist(Left, clip, frame);
        SmoothReviewedWrist(Right, clip, frame);
        BlendReviewedShape(Left, ReviewedHandFrame(Left, fingers, -across, false), false, weight, 1f, true, contact.aligned_digits);
        BlendReviewedShape(Right, ReviewedHandFrame(Right, fingers, across, false), false, weight, 1f, true, contact.aligned_digits);
        var left = PalmCenter(Left); var right = PalmCenter(Right);
        var mid = (left + right) * 0.5f;
        // The signer holds the joined hands at upper chest level with elbows below the wrists.
        if (contact.aligned_digits) mid += Space.up * 0.034f - Space.forward * 0.012f;
        float halfGap = contact.aligned_digits ? 0.0105f : 0.012f;
        MoveReviewedWrist(Left, Left.Hand.position + (mid + across * halfGap - left) * weight);
        MoveReviewedWrist(Right, Right.Hand.position + (mid - across * halfGap - right) * weight);
    }

    static Vector3 PalmCenter(HandRig rig)
    {
        return Vector3.Lerp(rig.Hand.position,
            (rig.Index[0].position+rig.Middle[0].position+rig.Ring[0].position+rig.Little[0].position)*0.25f,0.67f);
    }


    // Interpolate artist-reviewed palm directions in the avatar's anatomical
    // body space. These phase keys are reusable for open-hand gestures whose
    // original landmark extraction missed or curled the fingers.
    Quaternion ReviewedOpenRotation(int frame, ReviewedSupportGesture gesture, Vector3 across)
    {
        var keys = gesture.right_open_keys;
        if (keys == null || keys.Length == 0) return Right.Hand.rotation;
        var a = keys[0];
        var b = keys[keys.Length - 1];
        for (int i = 0; i < keys.Length - 1; i++)
            if (frame >= keys[i].frame && frame <= keys[i + 1].frame) { a = keys[i]; b = keys[i+1]; break; }
        var t = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(a.frame,b.frame,frame));
        var ca = (Space.up * a.up + Space.forward * a.forward + across * a.across).normalized;
        var cb = (Space.up * b.up + Space.forward * b.forward + across * b.across).normalized;
        var direction = Vector3.Slerp(ca,cb,t).normalized;
        var palm = Space.up - Space.forward * Mathf.Max(0.10f,Vector3.Dot(direction,Space.up));
        return ReviewedHandFrame(Right,direction,palm,false);
    }


    static bool InReviewedRange(int frame, int[] range)
    {
        return range != null && range.Length == 2 && frame >= range[0] && frame <= range[1];
    }

    static float ReviewedWeight(int frame, int[] phase)
    {
        if (phase == null || phase.Length != 4 || phase[0] >= phase[1] || phase[1] > phase[2] || phase[2] >= phase[3]) return 0f;
        return ReviewedWeight(frame, phase[0], phase[1], phase[2], phase[3]);
    }

    // Shared correction for isolated position spikes rather than indiscriminate
    // low-pass filtering: two reliable neighbours must agree, the middle
    // observation must be the outlier, and only the wrist is moved. Genuine
    // movement and clips with incomplete pose data are left alone.
    public void ApplyMotionQuality(int frame, SignClipData clip)
    {
        if (clip?.frames == null || frame < 1 || frame + 1 >= clip.frames.Length) return;
        foreach (var rig in new[] { Left, Right })
        {
            if (rig == null) continue;
            if (!MeasuredWristGoal(rig, clip, frame - 1, out var a)
                || !MeasuredWristGoal(rig, clip, frame, out var b)
                || !MeasuredWristGoal(rig, clip, frame + 1, out var c)) continue;
            var midpoint = (a + c) * 0.5f;
            if (Vector3.Distance(a, c) > 0.035f || Vector3.Distance(midpoint, b) < 0.035f) continue;
            if (Vector3.Distance(rig.Hand.position, b) > 0.020f) continue;
            // Limit correction to the physically supported neighbouring path.
            MoveReviewedWrist(rig, Vector3.MoveTowards(b, midpoint, 0.075f));
        }
    }

    bool MeasuredWristGoal(HandRig rig, SignClipData clip, int frame, out Vector3 goal)
    {
        goal = Vector3.zero;
        var pose = clip.frames[frame].pose;
        if (!SignerArm(pose, rig.Left, out _, out _, out var wrist)
            || !SignerShoulderMid(pose, rig.Left, out var mid, out _, clip)) return false;
        goal = KeepOutOfTorso(Space.shoulderMid + Space.ArmOffset(wrist - mid));
        return true;
    }


    void GuideReviewedWristSide(HandRig rig, Vector3 side, float weight, float margin)
    {
        if (weight <= 0f) return;
        var current = rig.Hand.position;
        var lateral = Vector3.Dot(current - Space.shoulderMid, side);
        if (lateral < margin)
            MoveReviewedWrist(rig, current + side * ((margin - lateral) * weight));
    }

    void SmoothReviewedWrist(HandRig rig, SignClipData clip, int frame)
    {
        var sum = Vector3.zero;
        float total = 0f;
        for (int offset = -3; offset <= 3; offset++)
        {
            int at = Mathf.Clamp(frame + offset, 0, clip.frames.Length - 1);
            var pose = clip.frames[at].pose;
            if (!SignerArm(pose, rig.Left, out _, out _, out var wrist)
                || !SignerShoulderMid(pose, rig.Left, out var mid, out _, clip)) continue;
            var weight = 4 - Mathf.Abs(offset);
            sum += KeepOutOfTorso(Space.shoulderMid + Space.ArmOffset(wrist - mid)) * weight;
            total += weight;
        }
        if (total > 0f)
            MoveReviewedWrist(rig, Vector3.Lerp(rig.Hand.position, sum / total, 0.90f));
    }

    void MoveReviewedWrist(HandRig rig, Vector3 goal)
    {
        var hand = rig.Hand.rotation;
        var pole = rig.LowerArm.position - rig.UpperArm.position;
        goal = KeepOutOfTorso(goal);
        pole = ChooseClearElbowPole(rig, goal, pole);
        ArmIK.Solve(rig.UpperArm, rig.LowerArm, rig.Hand, goal, pole);
        rig.Hand.rotation = hand;
    }


    static float ReviewedWeight(int frame, int start, int full, int hold, int end)
    {
        if (frame <= start || frame >= end) return 0f;
        if (frame >= full && frame <= hold) return 1f;
        return Mathf.SmoothStep(0f, 1f, frame < full
            ? (frame - start) / (float)(full - start) : (end - frame) / (float)(end - hold));
    }

    Quaternion ReviewedHandFrame(HandRig rig, Vector3 forward, Vector3 secondary, bool thumbUp)
    {
        // This specific VRM has flat, DOWN-facing palms in its T pose.
        // Choose physical palm direction or anatomical thumb side as the
        // second axis, independent of the landmark cross-product convention.
        var reference = thumbUp
            ? (restPosition[rig.Index[0]] - restPosition[rig.Little[0]]).normalized
            : -Space.up;
        return Quaternion.LookRotation(forward, secondary)
            * Quaternion.Inverse(Quaternion.LookRotation(rig.RestForward, reference))
            * rig.RestHandRotation;
    }

    void BlendReviewedShape(HandRig rig, Quaternion desired, bool fist, float weight, float thumbExtension = 1f, bool prayer = false, bool alignedPrayer = false)
    {
        var previous = new Dictionary<Transform, Quaternion>();
        foreach (var b in rig.Bones()) previous[b] = b.localRotation;
        rig.Hand.rotation = desired;
        var physicalPalm = (desired * Quaternion.Inverse(rig.RestHandRotation)) * -Space.up;
        var forward = desired * Quaternion.Inverse(rig.RestHandRotation) * rig.RestForward;
        foreach (var chain in new[] { rig.Index, rig.Middle, rig.Ring, rig.Little })
        {
            var axes = chain == rig.Index ? rig.IndexAxis : chain == rig.Middle ? rig.MiddleAxis
                : chain == rig.Ring ? rig.RingAxis : rig.LittleAxis;
            for (int i = 0; i < chain.Length; i++)
            {
                var b = chain[i];
                if (!b) continue;
                b.localRotation = restRotation[b];
                var digit = chain == rig.Index ? 0 : chain == rig.Middle ? 1 : chain == rig.Ring ? 2 : 3;
                var bend = fist ? (i == 0 ? 62f + 3f * digit : i == 1 ? 89f + 3f * digit : 55f + 3f * digit) : (i == 0 ? 3f + 2f * digit : i == 1 ? 5f + 2f * digit : 3f + digit);
                if (prayer) bend = i == 0 ? 1.5f : i == 1 ? 3f : 1.5f;
                if (!fist && !prayer && i == 0)
                {
                    var dir = (b.rotation * axes[i]).normalized;
                    var side = Vector3.ProjectOnPlane(rig.Index[0].position - rig.Little[0].position, dir).normalized;
                    var target = (dir + side * (1.5f - digit) * 0.045f).normalized;
                    if (target.sqrMagnitude > 1e-6f) b.rotation = Quaternion.FromToRotation(dir,target) * b.rotation;
                }
                var flexAxis = Vector3.Cross(forward, physicalPalm).normalized;
                b.rotation = Quaternion.AngleAxis(bend, flexAxis) * b.rotation;
                if (alignedPrayer)
                {
                    // Opposed flat palms: parallel extended digits converge only slightly
                    // toward the shared contact plane rather than retaining the rig's rest splay.
                    var axis = (forward + physicalPalm * (i == 0 ? 0.055f : 0.025f)).normalized;
                    AimBone(b, axes[i], axis);
                }
            }
        }
        // Thumb remains separate and extended on the thumbs-up fist.
        foreach (var b in rig.Thumb) if (b) b.localRotation = restRotation[b];
        if (prayer)
        {
            AimBone(rig.Thumb[0], rig.ThumbAxis[0], (forward - Space.forward * 0.36f).normalized);
            AimBone(rig.Thumb[1], rig.ThumbAxis[1], forward);
            AimBone(rig.Thumb[2], rig.ThumbAxis[2], forward);
        }
        else if (fist)
        {
            AimBone(rig.Thumb[0], rig.ThumbAxis[0], Vector3.Slerp((forward + physicalPalm * 0.45f).normalized, (Space.up * 0.66f + forward * 0.75f).normalized, thumbExtension));
            AimBone(rig.Thumb[1], rig.ThumbAxis[1], Vector3.Slerp((forward + physicalPalm).normalized, (Space.up * 0.94f + forward * 0.12f).normalized, thumbExtension));
            AimBone(rig.Thumb[2], rig.ThumbAxis[2], Vector3.Slerp(physicalPalm, (Space.up * 0.94f + physicalPalm * 0.24f).normalized, thumbExtension));
        }
        foreach (var b in rig.Bones()) b.localRotation = Quaternion.Slerp(previous[b], b.localRotation, weight);
    }

    void PoseArmOnly(HandRig rig, PoseFrameData pose, SignClipData clip)
    {
        if (rig == null || pose?.landmarks == null || pose.landmarks.Length < 17) return;
        var wrist = pose.landmarks[rig.Left ? 15 : 16];
        if (wrist == null) return;

        // A wrist outside the source frame is an extrapolated guess, not a
        // measurement: MediaPipe keeps a plausible-looking pose below or past
        // the crop. Normalising the rest arm from that guess (anchored at the
        // midline, with the avatar's narrower shoulders) swung a hanging arm
        // 30-45 degrees out to the side in a stiff open palm. Park an unseen
        // arm in the same relaxed stance as anim_rest.json instead: it is a
        // rest fallback, not an invented sign, and a wrist that re-enters the
        // frame takes over again on the next frame.
        if (!WristInFrame(wrist))
        {
            RestArm(rig);
            return;
        }

        var px = new Vector2(wrist.x * clip.width, wrist.y * clip.height);

        // The world pose carries a per-joint visibility, and the idle arm's
        // elbow/wrist are often below it even when the image point is fine (the
        // resting hand is partly occluded by the body or cropped at the frame
        // edge). If TryArmFromPose refuses, the arm used to be left in the
        // rig's T-pose: a horizontal arm hanging in the air for the whole clip.
        // Fall back to the same image-plane IK the signing hand uses, so the
        // idle arm follows the signer's wrist instead of freezing.
        if (TryArmFromPose(rig, pose, clip, px)) return;

        var goal = Space.WristTarget(px);
        goal = KeepOutOfTorso(goal);
        var shoulder = rig.UpperArm ? rig.UpperArm.position : Vector3.zero;
        var toGoal = goal - shoulder;
        var limit = rig.Reach * MaxReachFraction;
        if (toGoal.magnitude > limit && toGoal.sqrMagnitude > 1e-8f) goal = shoulder + toGoal.normalized * limit;

        var outward = rig.Left ? -Space.right : Space.right;
        var pole = (Vector3.down * 0.6f + outward * 0.8f).normalized;
        ArmIK.Solve(rig.UpperArm, rig.LowerArm, rig.Hand, goal, pole);
    }

    static bool WristInFrame(LandmarkPoint wrist)
    {
        if (wrist == null) return false;
        if (float.IsNaN(wrist.x) || float.IsNaN(wrist.y)) return false;
        return wrist.x >= 0f && wrist.x <= 1f
            && wrist.y >= 0f && wrist.y <= 1f;
    }

    // Relaxed arm hanging beside the thigh, matching the idle stance solved
    // by backend/make_idle_pose.py: wrist just below the hip and a little in
    // front, elbow bending slightly back and out, fingers down with the palm
    // towards the thigh. Used only when the source hides an idle wrist.
    void RestArm(HandRig rig)
    {
        if (!rig.UpperArm || !rig.LowerArm || !rig.Hand) return;
        var shoulder = rig.UpperArm.position;
        var outward = rig.Left ? -Space.right : Space.right;
        var reach = rig.Reach > 1e-3f ? rig.Reach : 0.496f;
        var goal = shoulder
                 + Vector3.down * (reach * 0.958f)
                 + outward * (reach * 0.212f)
                 + Space.forward * (reach * 0.060f);
        var pole = (-Space.forward + outward * 0.25f).normalized;
        ArmIK.Solve(rig.UpperArm, rig.LowerArm, rig.Hand, goal, pole);

        // A relaxed hand follows the solved forearm instead of keeping the
        // last sign shape or the straight T-pose blade.
        ApplyRelaxedHand(rig);
        rig.Hand.rotation = ClampWrist(rig, rig.Hand.rotation);
    }

    // Relaxed hand local rotations from backend/make_idle_pose.py's
    // anim_rest.json (converted from the baked VRM frame to Unity local,
    // x, -y, -z, w). The idle hand has the four fingers evenly curled 14/20/10
    // degrees and the palm facing the body; reusing these local rotations on
    // any forearm makes an unmeasured hand curl naturally instead of staying
    // a straight T-pose blade. Measured frames still replace every value.
    static Quaternion RelaxedJoint(bool left, string joint)
    {
        Quaternion q;
        switch (joint)
        {
            case "Hand": q = new Quaternion(0.039619452f, -0.176062554f, 0.134742599f, 0.974308323f); break;
            case "Index1": q = new Quaternion(0.037596981f, -0.009631946f, 0.115924963f, 0.992499418f); break;
            case "Index2": q = new Quaternion(0.056873377f, -0.010192090f, 0.178320657f, 0.982274546f); break;
            case "Index3": q = new Quaternion(0.029039999f, 0.001694575f, 0.085085452f, 0.995948931f); break;
            case "Middle1": q = new Quaternion(0.040304874f, -0.001356014f, 0.115003544f, 0.992546152f); break;
            case "Middle2": q = new Quaternion(0.057429274f, -0.001932146f, 0.163865295f, 0.984807753f); break;
            case "Middle3": q = new Quaternion(0.028824322f, -0.000969763f, 0.082245617f, 0.996194698f); break;
            case "Ring1": q = new Quaternion(0.040304874f, -0.001356014f, 0.115003544f, 0.992546152f); break;
            case "Ring2": q = new Quaternion(0.057429274f, -0.001932146f, 0.163865295f, 0.984807753f); break;
            case "Ring3": q = new Quaternion(0.029756567f, -0.012543768f, 0.088103987f, 0.995587710f); break;
            case "Little1": q = new Quaternion(0.042905027f, -0.001873525f, 0.114051679f, 0.992546152f); break;
            case "Little2": q = new Quaternion(0.061134158f, -0.002669532f, 0.162509009f, 0.984807753f); break;
            case "Little3": q = new Quaternion(0.029908026f, 0.008471796f, 0.074114307f, 0.996765172f); break;
            case "Thumb1": q = new Quaternion(0.703166061f, 0.246799311f, -0.243979713f, 0.620581574f); break;
            case "Thumb2": q = new Quaternion(-0.000059869f, -0.002794441f, 0.022355300f, 0.999746182f); break;
            case "Thumb3": q = new Quaternion(0.000382159f, 0.008001689f, -0.040174627f, 0.999160561f); break;
            default: return Quaternion.identity;
        }
        return left ? q : new Quaternion(q.x, -q.y, -q.z, q.w);
    }

    static void ApplyRelaxedHand(HandRig rig)
    {
        if (rig == null || !rig.Hand) return;
        rig.Hand.localRotation = RelaxedJoint(rig.Left, "Hand");
        ApplyRelaxedChain(rig.Thumb, rig.Left, "Thumb");
        ApplyRelaxedChain(rig.Index, rig.Left, "Index");
        ApplyRelaxedChain(rig.Middle, rig.Left, "Middle");
        ApplyRelaxedChain(rig.Ring, rig.Left, "Ring");
        ApplyRelaxedChain(rig.Little, rig.Left, "Little");
    }

    static void ApplyRelaxedChain(Transform[] chain, bool left, string prefix)
    {
        if (chain == null) return;
        for (var i = 0; i < chain.Length; i++)
            if (chain[i]) chain[i].localRotation = RelaxedJoint(left, prefix + (i + 1));
    }

    // The 21 hand joints the retarget uses for orientation: the metric 3D set
    // when the clip carries one, otherwise the image landmarks projected to
    // pixels. Validation reads the same source, or it would score the retarget
    // against a reference it no longer follows.
    // A/B result, help_me, same render: the metric hand set is numerically more
    // faithful (it recovers curl the image projection flattens, e.g. a thumbs-up
    // that read as a flat 20 deg hand) but it renders WORSE on this rig - the
    // avatar's finger bones are short and rigid-aimed, so full curl makes the
    // fingers intersect the palm and each other. Default stays on the image
    // path until finger joint limits exist. The world data is still extracted
    // and kept, so switching this back is one line.
    public static bool UseWorldHand = true;

    public static Vector3[] HandSource(HandFrame hand, SignClipData clip)
    {
        var px = new Vector3[21];
        for (var i = 0; i < 21; i++) px[i] = SignClip.ToPixels(hand.landmarks[i], clip.width, clip.height);
        if (!UseWorldHand) return px;
        if (hand.world == null || hand.world.Length < 21) return px;

        var w3 = new Vector3[21];
        for (var i = 0; i < 21; i++)
        {
            var p = hand.world[i];
            if (p == null || float.IsNaN(p.x) || float.IsNaN(p.y) || float.IsNaN(p.z)) return px;
            w3[i] = new Vector3(p.x, p.y, p.z);
        }
        return w3;
    }

    // A signer's palm can genuinely turn over. A single erroneous normal must
    // not select the opposite hemisphere for the rest of a continuous track.
    // Accept or reject that hemisphere only when nearby metric samples agree
    // with both the detector's anatomical side and the independent body wrist.
    // Otherwise the existing continuity hold remains the conservative fallback.
    static int PalmNormalConsensus(HandRig rig, SignClipData clip, PoseFrame frame, Vector3 normal)
    {
        if (!UseWorldHand || clip?.frames == null || frame == null) return 0;
        var index = System.Array.IndexOf(clip.frames, frame);
        if (index < 0) return 0;
        var expected = rig.Left ? "Left" : "Right";
        int same = 0, opposite = 0;
        for (var i = Mathf.Max(0, index - 2); i <= Mathf.Min(clip.frames.Length - 1, index + 2); i++)
        {
            var candidate = clip.frames[i];
            if (candidate?.hands == null) continue;
            var h = BestHand(candidate.hands, rig.Left, candidate.pose);
            if (h?.world == null || h.world.Length < 21 || h.handedness_score < 0.9f) continue;
            if (!string.Equals(h.handedness, expected, System.StringComparison.OrdinalIgnoreCase)
                || !string.Equals(PoseSide(h, candidate.pose), expected, System.StringComparison.OrdinalIgnoreCase)) continue;
            var points = HandSource(h, clip);
            PalmFrame(points[0], points[5], points[9], points[13], points[17], out var f, out var n, out _);
            if (float.IsNaN(f.x) || n.sqrMagnitude < 0.5f) continue;
            var agreement = Vector3.Dot(normal, n);
            if (agreement > 0.7f) same++;
            else if (agreement < -0.7f) opposite++;
        }
        if (same >= 3 && same - opposite >= 2) return 1;
        if (opposite >= 3 && opposite - same >= 2) return -1;
        return 0;
    }

    void ApplyHand(HandRig rig, HandFrame hand, SignClipData clip, PoseFrame frame)
    {
        var pose = frame.pose;
        var px = new Vector3[21];
        for (var i = 0; i < 21; i++) px[i] = SignClip.ToPixels(hand.landmarks[i], clip.width, clip.height);

        // Orientation and finger directions come from the metric 3D set when the
        // clip has one. The image landmarks carry a z that is only weakly scaled â€”
        // measured at about a third of the metric depth â€” so fingertips aimed at
        // the camera flatten into the palm plane: 28 degrees of finger-direction
        // error against the metric set, which is the difference between a
        // handshape that reads and one that looks like a mitten. Position still
        // comes from pixels, because the image plane is where the wrist itself is
        // measured most accurately.
        var h3 = HandSource(hand, clip);

        // --- the signer's palm frame, in world space -----------------------
        var wrist = px[0];
        Vector3 fSigner, nSigner, sSigner;
        PalmFrame(h3[0], h3[5], h3[9], h3[13], h3[17], out fSigner, out nSigner, out sSigner);
        if (float.IsNaN(fSigner.x)) return;

        // index x little is the palm plane, which is a property of the hand and
        // should keep one sign for a whole clip. When those two knuckles line up
        // with the camera the product gets short and its direction is set by
        // landmark noise, which inverts it for a frame - and an inverted normal
        // is a 180 degree roll about the fingers, the worst-looking frame in the
        // clip. 3.4% of hand-frames invert like this, with a well-defined palm
        // plane, which is a mirrored detection rather than a real turnover: a
        // signing hand cannot turn over inside 40 ms. Left alone they are 982
        // single-frame rolls over the corpus; keeping the previous sign leaves
        // 165. Side and normal flip together to leave the (forward, normal, side)
        // triple right-handed. The finger *directions* are invariant to both
        // changing, but the hand's roll is not, so the knuckle layout and the
        // per-joint clamp follow the corrected sign and the finger channels
        // deviate from these frames' measurements - about 0.7 deg of mean error
        // over the corpus. That is a deliberate trade for what the clip looks
        // like; see README.
        //
        // Two alternatives were baked and measured, and both scored worse on
        // every handshape channel: leaving the sign alone is 1.59 deg but brings
        // the 982 one-frame rolls back, and a 5-frame median on the sign (which
        // lets a sustained reversal through) is 2.61 deg without a visual gain.
        // Only corroborated metric and anatomical-side evidence can overturn the continuity prior.
        var carry = HandRig.PalmSignContinuity && rig.LastPalmNormal.HasValue;
        var consensus = HandRig.PalmSignContinuity ? PalmNormalConsensus(rig, clip, frame, nSigner) : 0;
        var flipped = consensus < 0 || (consensus == 0 && carry && Vector3.Dot(nSigner, rig.LastPalmNormal.Value) < 0f);
        if (flipped)
        {
            nSigner = -nSigner;
            sSigner = -sSigner;
        }
        rig.LastPalmNormal = nSigner;

        var fWorld = Space.Direction(fSigner);
        var nWorld = Space.Direction(nSigner);
        var sWorld = Space.Direction(sSigner);

        // The hand's own rotation needs the palm normal as an *axial* vector.
        // Space.Direction is a point inversion (x,y,z -> -x,-y,-z), which is an
        // improper map, so an axial vector picks up an extra factor of -1: its
        // correct image is +nSigner. Feeding it -nSigner here, while the rest
        // normal is physical, rotated every hand 180 degrees about the fingers.
        // The finger transfer below keeps the frame version, because there the
        // three vectors are just a basis for rebuilding a landmark direction.
        var palmUp = nSigner;

        // --- arm -----------------------------------------------------------
        // With body pose the shoulder, elbow and wrist are all measured, so the
        // arm is posed directly and the elbow angle is the signer's own. Without
        // it, fall back to the hand-only path, which invents the arm.
        //
        // The hand's own wrist landmark supplies the lateral and vertical
        // offset; pose world landmarks flatten real height differences (two
        // wrists 100 mm apart on screen came out 17 mm apart in world), and the
        // wrist pixel is the one measurement that is reliably in the same plane
        // as the signer's body. Depth still comes from pose, because a single
        // camera cannot measure it from pixels.
        var fromPose = TryArmFromPose(rig, pose, clip, new Vector2(wrist.x, wrist.y));
        if (fromPose)
        {
            PoseArmFrames++;
        }
        else
        {
            IkArmFrames++;
            // The clip has no depth, so the anchor lives at a fixed distance in
            // front of the chest. If the resulting point is out of the arm's
            // reach the IK would lock the elbow straight, which reads as a stiff
            // robot arm, so the goal is pulled back onto a smaller sphere first.
            var goal = Space.WristTarget(wrist);
            goal = KeepOutOfTorso(goal);
            var shoulder = rig.UpperArm ? rig.UpperArm.position : Vector3.zero;
            var toGoal = goal - shoulder;
            var limit = rig.Reach * MaxReachFraction;
            if (toGoal.magnitude > limit && toGoal.sqrMagnitude > 1e-8f) goal = shoulder + toGoal.normalized * limit;

            var outward = rig.Left ? -Space.right : Space.right;
            var pole = (Vector3.down * 0.6f + outward * 0.8f).normalized;
            ArmIK.Solve(rig.UpperArm, rig.LowerArm, rig.Hand, goal, pole);
        }

        // --- hand orientation: rotate the rest palm frame onto the new one ---
        // The palm frame is used as measured. Do not try to "clean" its roll with
        // the forearm: the forearm is only in the palm plane while the wrist is
        // straight, and the signs where it matters are the ones with a bent wrist,
        // where the forearm is close to parallel to the palm normal. Rebuilding the
        // normal from hand forward x forearm then collapses to a meaningless frame
        // and rolls the hand onto its edge. Noise in the raw frame is reduced in
        // PalmFrame instead, by averaging four knuckle measurements.
        // Align polar axes directly (finger direction and thumb side). This
        // avoids palm-normal chirality ambiguity under the camera reflection.
        var thumbSide = Vector3.ProjectOnPlane(h3[5] - h3[17], fSigner).normalized;
        var restThumbSide = Vector3.ProjectOnPlane(restPosition[rig.Index[0]] - restPosition[rig.Little[0]], rig.RestForward).normalized;
        var measuredThumbSide = Space.Direction(flipped ? -thumbSide : thumbSide);
        var delta = thumbSide.sqrMagnitude > 1e-6f && restThumbSide.sqrMagnitude > 1e-6f
            ? Quaternion.LookRotation(fWorld, measuredThumbSide) * Quaternion.Inverse(Quaternion.LookRotation(rig.RestForward, restThumbSide))
            : Quaternion.LookRotation(fWorld, palmUp) * Quaternion.Inverse(Quaternion.LookRotation(rig.RestForward, rig.RestNormal));
        var handRotation = delta * rig.RestHandRotation;
        var handFinal = ClampWrist(rig, handRotation);
        rig.Hand.rotation = handFinal;
        // Transfer thumb directions in the actual clamped palm frame.
        var actualDelta = handFinal * Quaternion.Inverse(rig.RestHandRotation);
        var actualF = actualDelta * rig.RestForward;
        var actualThumb = actualDelta * restThumbSide;
        var sourceThumb = flipped ? -thumbSide : thumbSide;
        var sourceThird = Vector3.Cross(fSigner, sourceThumb).normalized;
        var actualThird = -Vector3.Cross(actualF, actualThumb).normalized;
        if (thumbSide.sqrMagnitude > 1e-6f && actualThumb.sqrMagnitude > 1e-6f)
            AimChain(rig.Thumb, rig.ThumbAxis, h3, 1, fSigner, sourceThird, sourceThumb, actualF, actualThird, actualThumb);
        else AimChain(rig.Thumb, rig.ThumbAxis, h3, 1, fSigner, nSigner, sSigner, fWorld, nWorld, sWorld);
        AimAnatomicalFinger(rig, rig.Index, rig.IndexAxis, h3, 5, fSigner);
        AimAnatomicalFinger(rig, rig.Middle, rig.MiddleAxis, h3, 9, fSigner);
        AimAnatomicalFinger(rig, rig.Ring, rig.RingAxis, h3, 13, fSigner);
        AimAnatomicalFinger(rig, rig.Little, rig.LittleAxis, h3, 17, fSigner);
        FitThumbContact(rig, clip, frame, h3);

    }

    // Poses the arm from measured joints: put the wrist where the signer's wrist
    // was, relative to the body's midline, and bend the elbow toward the
    // signer's own elbow.
    //
    // The body pose is a metric 3D chain: shoulder, elbow and wrist in metres,
    // with fixed limb lengths. Using its 3D offsets for the wrist and elbow
    // keeps the whole arm in one consistent space. Pixel lateral/vertical
    // offsets were tried and rejected: the hands sign in front of the body,
    // closer to the camera than the shoulders, so the shoulder-spacing
    // metres-per-pixel magnifies them by 15-60% (worst on hi_how_are_you,
    // where it was 1.3x). That pushed both hands outside the torso silhouette
    // and, even with depth invented separately, forced the elbows out to the
    // side and back like wings. Pixel wrists also had to have depth invented
    // from a prior, which put the hands either too close or too far in front of
    // the chest and snapped whenever the prior changed.
    //
    // The offsets are anchored to the shoulder midpoint rather than this arm's
    // joint, because the avatar's shoulder joints sit 104 mm from the midline
    // against the signer's 166 mm while its shoulder mesh is full human width.
    // Anchoring at the joint would push every hand 62 mm outboard relative to
    // the body; midline anchoring matches where the signer held the hand
    // against their torso.
    bool TryArmFromPose(HandRig rig, PoseFrameData pose, SignClipData clip, Vector2 wristPx)
    {
        if (!rig.UpperArm || !rig.LowerArm || !rig.Hand) return false;
        if (!SignerArm(pose, rig.Left, out var shoulder, out var elbow, out var wrist)) return false;
        if (pose.landmarks == null || pose.landmarks.Length < 17 || clip == null) return false;
        if (!SignerShoulderMid(pose, rig.Left, out var mid, out _, clip)) return false;

        // Reject a corrupted pose frame rather than throwing the arm somewhere
        // absurd: the three joints should span roughly a human arm, and the
        // wrist should not be tens of centimetres off the end of the forearm.
        var upper = elbow - shoulder;
        var lower = wrist - elbow;
        if (upper.sqrMagnitude < 1e-4f || lower.sqrMagnitude < 1e-4f) return false;
        var span = shoulder - mid;
        if (float.IsNaN(span.x) || float.IsNaN(span.y) || float.IsNaN(span.z)) return false;

        var goal = Space.shoulderMid + Space.ArmOffset(wrist - mid);
        goal = KeepOutOfTorso(goal);

        var limit = rig.Reach * MaxReachFraction;
        var shoulderJoint = rig.UpperArm.position;
        var toGoal = goal - shoulderJoint;
        if (toGoal.magnitude > limit) goal = shoulderJoint + toGoal.normalized * limit;

        // Elbow direction from the measured elbow, relative to this arm's own
        // shoulder joint - the same origin ArmIK's bend plane uses. Using the
        // body midline instead added the signer's shoulder offset (166 mm) to
        // the elbow's lateral direction, so the avatar's elbows (whose joints
        // sit only 104 mm out) flared a further 62 mm sideways: the chicken-wing
        // silhouette on frames 60-100 of hi_how_are_you, and "hands on hips" on
        // pose-only frames. The shoulder-relative vector keeps the elbow under
        // the shoulder, where the signer held it.
        var pole = Space.ArmOffset(elbow - shoulder);
        if (pole.sqrMagnitude < 1e-5f)
        {
            var outward = rig.Left ? -Space.right : Space.right;
            pole = (Space.up * -0.55f + outward * 0.55f + Space.forward * 0.12f).normalized;
        }
        pole = ChooseClearElbowPole(rig, goal, pole);
        ArmIK.Solve(rig.UpperArm, rig.LowerArm, rig.Hand, goal, pole);
        return true;
    }

    // The wrist can be clear of the torso while its forearm passes through it.
    // In particular, the inboard shoulder joint of this VRM puts the elbow of
    // a close-to-body sign inside the shirt even with a correct wrist target.
    // Search the analytic elbow circle for the smallest bend-plane correction
    // that keeps the arm outside the measured body cross-section. This changes
    // neither segment length nor wrist target, and leaves already-clear poses
    // alone. The small angular cost favours the measured elbow direction.
    Vector3 ChooseClearElbowPole(HandRig rig, Vector3 target, Vector3 measuredPole)
    {
        var shoulder = rig.UpperArm.position;
        var l1 = Vector3.Distance(shoulder, rig.LowerArm.position);
        var l2 = Vector3.Distance(rig.LowerArm.position, rig.Hand.position);
        var toTarget = target - shoulder;
        if (l1 < 1e-4f || l2 < 1e-4f || toTarget.sqrMagnitude < 1e-8f) return measuredPole;
        var direction = toTarget.normalized;
        var distance = Mathf.Clamp(toTarget.magnitude, Mathf.Abs(l1 - l2) + 1e-3f, l1 + l2 - 1e-3f);
        var cosine = Mathf.Clamp((l1 * l1 + distance * distance - l2 * l2) / (2f * l1 * distance), -1f, 1f);
        var perpendicular = Vector3.ProjectOnPlane(measuredPole, direction);
        if (perpendicular.sqrMagnitude < 1e-6f) return measuredPole;
        perpendicular.Normalize();
        var center = shoulder + direction * (cosine * l1);
        var radius = l1 * Mathf.Sqrt(Mathf.Max(0f, 1f - cosine * cosine));
        var elbow = center + perpendicular * radius;
        var bestPenalty = ArmIntersectionPenalty(shoulder, elbow, target);
        if (bestPenalty < 1e-6f) return measuredPole;
        var best = perpendicular;
        for (var angle = -100; angle <= 100; angle += 5)
        {
            if (angle == 0) continue;
            var candidate = Quaternion.AngleAxis(angle, direction) * perpendicular;
            var point = center + candidate * radius;
            var normalizedAngle = angle / 45f;
            var score = ArmIntersectionPenalty(shoulder, point, target)
                + 0.0003f * normalizedAngle * normalizedAngle;
            if (score < bestPenalty)
            {
                bestPenalty = score;
                best = candidate;
            }
        }
        return best;
    }

    float ArmIntersectionPenalty(Vector3 shoulder, Vector3 elbow, Vector3 wrist)
    {
        // Skip the rig's deliberately inboard shoulder; sample the lower part
        // of the upper arm and the complete forearm where clipping is visible.
        float score = 0f;
        foreach (var t in new[] { 0.6f, 0.8f, 1f })
            score += Sq(ArmBodyPenetration(Vector3.Lerp(shoulder, elbow, t)));
        foreach (var t in new[] { 0.25f, 0.5f, 0.75f })
            score += Sq(ArmBodyPenetration(Vector3.Lerp(elbow, wrist, t)));
        return score;
    }

    float ArmBodyPenetration(Vector3 point)
    {
        var rel = point - Space.origin;
        var lateral = Mathf.Abs(Vector3.Dot(rel, Space.right));
        var depth = Vector3.Dot(rel, Space.forward);
        BodyProfile(Vector3.Dot(rel, Space.up), out var width, out var front);
        const float margin = 0.022f; // allow the arm mesh some thickness
        var lateralDistance = width + margin - lateral;
        if (lateralDistance <= 0f) return 0f;
        var u = Mathf.Clamp01(lateral / Mathf.Max(width, 1e-4f));
        var shape = Mathf.Pow(Mathf.Max(0f, 1f - u * u * u), 1f / 3f);
        var depthDistance = front * shape + margin - depth;
        return Mathf.Max(0f, Mathf.Min(lateralDistance, depthDistance));
    }

    // The signer's shoulder midpoint in pose metres and in pixels. Both are
    // needed because the lateral/vertical offset is read from pixels while the
    // depth comes from the metric pose. Falls back to the same-side shoulder on
    // a frame where only one shoulder landmark is usable, which is the old
    // behaviour and keeps those frames posed rather than abandoned.
    bool SignerShoulderMid(PoseFrameData pose, bool left, out Vector3 mid, out Vector2 midPx, SignClipData clip)
    {
        mid = Vector3.zero;
        midPx = Vector2.zero;
        if (pose?.world == null || pose.world.Length < 25) return false;
        if (pose.landmarks == null || pose.landmarks.Length < 13) return false;

        var leftWorld = pose.world[11];
        var rightWorld = pose.world[12];
        var leftPx = pose.landmarks[11];
        var rightPx = pose.landmarks[12];

        if (Reliable(leftWorld) && Reliable(rightWorld) && Reliable(leftPx) && Reliable(rightPx))
        {
            mid = 0.5f * (World(leftWorld) + World(rightWorld));
            midPx = new Vector2(0.5f * (leftPx.x + rightPx.x) * clip.width,
                                0.5f * (leftPx.y + rightPx.y) * clip.height);
            return true;
        }

        var sideWorld = pose.world[left ? 11 : 12];
        var sidePx = pose.landmarks[left ? 11 : 12];
        if (!Reliable(sideWorld) || !Reliable(sidePx)) return false;
        mid = World(sideWorld);
        midPx = new Vector2(sidePx.x * clip.width, sidePx.y * clip.height);
        return true;
    }

    // The measured shoulder, elbow and wrist for one arm, in the signer's own
    // metres. Public so validation can compare against the same numbers.
    public bool SignerArm(PoseFrameData pose, bool left, out Vector3 shoulder, out Vector3 elbow, out Vector3 wrist)
    {
        shoulder = elbow = wrist = Vector3.zero;
        if (pose?.world == null || pose.world.Length < 25) return false;

        var s = pose.world[left ? 11 : 12];
        var e = pose.world[left ? 13 : 14];
        var w = pose.world[left ? 15 : 16];
        if (!Reliable(s) || !Reliable(e) || !Reliable(w)) return false;

        shoulder = World(s);
        elbow = World(e);
        wrist = World(w);
        return true;
    }

    // Signer arm directions mapped into avatar space, or false when pose is
    // missing and the IK fallback has to be used.
    public bool PoseArmDirections(HandRig rig, PoseFrameData pose, out Vector3 upper, out Vector3 lower)
    {
        upper = lower = Vector3.zero;
        if (!rig.UpperArm || !rig.LowerArm) return false;
        if (!SignerArm(pose, rig.Left, out var shoulder, out var elbow, out var wrist)) return false;

        upper = elbow - shoulder;
        lower = wrist - elbow;
        if (upper.sqrMagnitude < 1e-8f || lower.sqrMagnitude < 1e-8f) return false;

        upper = Space.Direction(upper.normalized);
        lower = Space.Direction(lower.normalized);
        return true;
    }

    // Pose world landmarks are metres with y down and z away from the camera,
    // the same axis order as the image landmarks, so Space.Direction maps them
    // the same way it maps the hands.
    static Vector3 World(LandmarkPoint p) { return new Vector3(p.x, p.y, p.z); }

    static bool Reliable(LandmarkPoint p)
    {
        if (p == null) return false;
        if (float.IsNaN(p.x) || float.IsNaN(p.y) || float.IsNaN(p.z)) return false;
        return p.visibility <= 0f || p.visibility >= 0.5f;
    }

    static void AimBone(Transform bone, Vector3 axis, Vector3 dir)
    {
        if (!bone || axis.sqrMagnitude < 1e-8f || dir.sqrMagnitude < 1e-8f) return;
        var current = (bone.rotation * axis).normalized;
        if (current.sqrMagnitude < 1e-8f) return;
        bone.rotation = Quaternion.FromToRotation(current, dir) * bone.rotation;
    }

    // Palm basis from the wrist and the four knuckles. The forward axis is the
    // average of wrist->knuckle for index, middle, ring and little: four
    // measurements of the same direction, so MediaPipe z noise averages down
    // instead of wobbling the hand. The normal is the palm plane, which the index
    // and little knuckles define, with the wrist->middle knuckle direction
    // removed from it (the wrist never sits exactly in the palm plane). Side
    // completes a right-handed set: side = forward x normal.
    //
    // Normal is still taken from index x little rather than from
    // forward x knuckle-line, because the two differ in sign under the corpus's
    // mixed handedness, and the landmarks' own choice of points already encodes
    // the correct one.
    public static void PalmFrame(Vector3 wrist, Vector3 indexMcp, Vector3 middleMcp, Vector3 ringMcp,
                                 Vector3 littleMcp,
                                 out Vector3 forward, out Vector3 normal, out Vector3 side)
    {
        forward = (indexMcp - wrist) + (middleMcp - wrist) + (ringMcp - wrist) + (littleMcp - wrist);
        normal = Vector3.Cross(indexMcp - wrist, littleMcp - wrist);
        side = Vector3.zero;
        if (forward.sqrMagnitude < 1e-12f || normal.sqrMagnitude < 1e-12f)
        {
            forward = new Vector3(float.NaN, float.NaN, float.NaN);
            normal = Vector3.zero;
            return;
        }
        forward.Normalize();
        normal.Normalize();

        // Unity's Vector3.Cross is left-handed: for the same numeric inputs it
        // returns the negative of the right-handed cross. Negate so this frame
        // is a genuine right-handed (forward, normal, side) triple. That matters
        // because the signer's landmarks reach this function already mapped into
        // Unity space by Space.Direction, which is a point inversion, and the
        // same construct has to mean the same thing on both sides. Building it
        // the other way round rolled each hand 180 degrees about the fingers:
        // palms faced backwards and the fingers were mirrored inside the palm.
        normal = -normal;

        // The wrist is meant to lie in the palm plane, but it never quite does,
        // so remove the component of the normal along forward.
        normal = (normal - forward * Vector3.Dot(normal, forward)).normalized;
        side = -Vector3.Cross(forward, normal);
    }

    // Limits how far the wrist can bend away from the forearm. The measured palm
    // orientation is kept; only the excess beyond MaxWristFlexion is removed, by
    // rotating the hand about the axis that closes the gap, so the handshape
    // itself is unchanged.
    Quaternion ClampWrist(HandRig rig, Quaternion desired)
    {
        if (!rig.LowerArm) return desired;

        var forearm = (rig.Hand.position - rig.LowerArm.position).normalized;
        if (forearm.sqrMagnitude < 1e-8f) return desired;

        // The hand's own forward axis, in the hand bone's local space, fixed at rest.
        var localForward = Quaternion.Inverse(rig.RestHandRotation) * rig.RestForward;
        var forward = (desired * localForward).normalized;

        var flexion = Vector3.Angle(forearm, forward);
        if (flexion <= MaxWristFlexion) return desired;

        var axis = Vector3.Cross(forward, forearm).normalized;
        if (axis.sqrMagnitude < 1e-8f) return desired;
        return Quaternion.AngleAxis(flexion - MaxWristFlexion, axis) * desired;
    }

    // Extract signed angles in an anatomical palm frame. An unsigned angle
    // turns even a backwards or sideways landmark error into a tight curl.
    // The VRM's neutral fingers are nearly parallel, so use palm forward for
    // abduction rather than the radial wrist-to-knuckle line.
    struct FingerAngles
    {
        public float spread, mcp, pip, dip, quality;
    }

    static Vector3 SourcePalmFacing(HandRig rig, Vector3[] points, Vector3 forward, Vector3 thumbSide)
    {
        // MediaPipe's image/metric axes have the opposite palm chirality to
        // the imported avatar. The labels here have already been assigned
        // against body wrists. A strongly flexed fist can independently
        // resolve an occasional mirrored detection: four fingers cannot
        // all hyperextend by forty degrees.
        var palm = Vector3.Cross(forward, thumbSide).normalized * (rig.Left ? 1f : -1f);
        int forwardBends = 0, backwardBends = 0;
        foreach (var k in new[] { 5, 9, 13, 17 })
        {
            var proximal = (points[k + 1] - points[k]).normalized;
            var middle = (points[k + 2] - points[k + 1]).normalized;
            if (proximal.sqrMagnitude < 0.5f || middle.sqrMagnitude < 0.5f) continue;
            var p = Vector3.Dot(proximal, palm);
            // Count only strong MCP flexion accompanied by the next segment
            // pointing back towards the palm, not an isolated splay.
            if (Vector3.Dot(middle, forward) > 0.25f) continue;
            if (p > 0.50f) forwardBends++;
            if (p < -0.50f) backwardBends++;
        }
        if (backwardBends >= 3 && forwardBends == 0) palm = -palm;
        return palm;
    }

    static FingerAngles MeasureFinger(Vector3[] joints, int start, Vector3 forward, Vector3 side, Vector3 palm)
    {
        var p = joints[start + 1] - joints[start];
        var m = joints[start + 2] - joints[start + 1];
        var d = joints[start + 3] - joints[start + 2];
        if (p.sqrMagnitude < 1e-10f || m.sqrMagnitude < 1e-10f || d.sqrMagnitude < 1e-10f) return default;
        p.Normalize(); m.Normalize(); d.Normalize();
        var planar = Vector3.ProjectOnPlane(p, palm);
        // Azimuth is poorly determined when the proximal phalanx is curled
        // perpendicular to the palm. Bias to its neutral straight-ahead axis
        // rather than allowing arbitrary spread in a closed fist.
        var strength = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(0.15f, 0.65f, planar.magnitude));
        var az = Mathf.Atan2(Vector3.Dot(p, side), Vector3.Dot(p, forward)) * Mathf.Rad2Deg;
        var spread = Mathf.Clamp(az, -22f, 22f) * strength;
        var theta = spread * Mathf.Deg2Rad;
        var baseDir = (Mathf.Cos(theta) * forward + Mathf.Sin(theta) * side).normalized;
        float Elevation(Vector3 v) => Mathf.Atan2(Vector3.Dot(v, palm), Vector3.Dot(v, baseDir)) * Mathf.Rad2Deg;
        var a = Elevation(p); var b = Elevation(m); var c = Elevation(d);
        var mcp = Mathf.Clamp(a, -12f, 82f);
        var pip = Mathf.Clamp(Mathf.DeltaAngle(a, b), -5f, 105f);
        var dip = Mathf.Clamp(Mathf.DeltaAngle(b, c), -8f, Mathf.Min(75f, 28f + 0.85f * Mathf.Max(0f, pip)));
        // Where a segment lies mostly outside this flexion plane there is
        // little evidence for its angle. Blend toward the coupled hinge
        // rather than treating lateral noise as another joint bend.
        float PlaneConfidence(Vector3 v)
        {
            var xy = new Vector2(Vector3.Dot(v, baseDir), Vector3.Dot(v, palm));
            return Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(0.35f, 0.80f, xy.magnitude));
        }
        var mq = PlaneConfidence(m); var dq = PlaneConfidence(d);
        pip = Mathf.Lerp(Mathf.Max(0f, mcp) * 0.7f, pip, mq);
        dip = Mathf.Lerp(Mathf.Max(0f, pip) * 0.55f, dip, dq);
        return new FingerAngles { spread = spread, mcp = mcp, pip = pip, dip = dip, quality = Mathf.Min(mq, dq) };
    }

    void AimAnatomicalFinger(HandRig rig, Transform[] chain, Vector3[] axes,
                             Vector3[] joints, int start, Vector3 sourceForward)
    {
        if (chain == null || axes == null || chain.Length != 3) return;
        var side = Vector3.ProjectOnPlane(joints[5] - joints[17], sourceForward).normalized;
        if (side.sqrMagnitude < 0.5f) return;
        var sourcePalm = SourcePalmFacing(rig, joints, sourceForward, side);
        var fit = MeasureFinger(joints, start, sourceForward, side, sourcePalm);
        var delta = rig.Hand.rotation * Quaternion.Inverse(rig.RestHandRotation);
        var fwd = (delta * rig.RestForward).normalized;
        var rigSide = Vector3.ProjectOnPlane(rig.Index[0].position - rig.Little[0].position, fwd).normalized;
        // Derive the physical palm plane from the model's measured knuckles.
        // In the asset's palms-down neutral pose the side facing down is volar.
        var restPalm = Vector3.ProjectOnPlane(-Space.up, rig.RestForward).normalized;
        var restSide = Vector3.ProjectOnPlane(restPosition[rig.Index[0]] - restPosition[rig.Little[0]], rig.RestForward).normalized;
        restPalm = Vector3.ProjectOnPlane(restPalm, restSide).normalized;
        var palm = (delta * restPalm).normalized;
        if (palm.sqrMagnitude < 0.5f || rigSide.sqrMagnitude < 0.5f) return;

        float t = fit.spread * Mathf.Deg2Rad;
        var baseDir = (Mathf.Cos(t) * fwd + Mathf.Sin(t) * rigSide).normalized;
        var hinge = Vector3.Cross(baseDir, palm).normalized;
        if (hinge.sqrMagnitude < 0.5f) return;
        var cumulative = 0f;
        // Each segment targets the measured *absolute* planar elevation. The
        // actual rest orientation of each bone may already contain a bend;
        // aiming it absolutely avoids adding that rest curl a second time.
        // PIP and DIP share one flexion plane and cannot twist sideways.
        var angles = new[] { fit.mcp, fit.pip, fit.dip };
        for (var i = 0; i < 3; i++)
        {
            var bone = chain[i];
            if (!bone || !restRotation.TryGetValue(bone, out var neutral)) continue;
            bone.localRotation = neutral;
            cumulative += angles[i];
            var target = Quaternion.AngleAxis(cumulative, hinge) * baseDir;
            var current = (bone.rotation * axes[i]).normalized;
            if (current.sqrMagnitude < 0.5f) continue;
            if (i == 0)
            {
                // Rotate from neutral with the same plane orientation, then
                // flex around the new knuckle hinge; no uncontrolled roll.
                var neutralPlanar = Vector3.ProjectOnPlane(current, palm).normalized;
                if (neutralPlanar.sqrMagnitude > 0.5f)
                {
                    var yaw = Vector3.SignedAngle(neutralPlanar, baseDir, palm);
                    bone.rotation = Quaternion.AngleAxis(yaw, palm) * bone.rotation;
                    current = (bone.rotation * axes[i]).normalized;
                }
            }
            var projected = Vector3.ProjectOnPlane(current, hinge).normalized;
            if (projected.sqrMagnitude < 0.5f) continue;
            var correction = Vector3.SignedAngle(projected, target, hinge);
            // Remove the tiny off-plane component of the measured rest axis,
            // without rotating any phalanx around its own length.
            if (Vector3.Dot(current, projected) < 0.99999f)
                bone.rotation = Quaternion.FromToRotation(current, projected) * bone.rotation;
            bone.rotation = Quaternion.AngleAxis(correction, hinge) * bone.rotation;
        }
    }


    // Distal bone ends lack tip transforms in this VRM. Ratios measured from
    // the 98th-percentile distal-weighted mesh vertices (both hands) are
    // relative to the medial segment: thumb .79, index 1.17, middle 1.10,
    // ring 1.07 and little 1.05. Scale with the actual rig rather than meters.
    static Vector3 PadTip(Transform[] chain, Vector3[] axes, float lengthRatio)
    {
        if (chain == null || chain.Length != 3 || !chain[1] || !chain[2]) return Vector3.zero;
        float length = Vector3.Distance(chain[1].position, chain[2].position) * lengthRatio;
        return chain[2].position + (chain[2].rotation * axes[2]).normalized * length;
    }

    static float TipGap(Vector3[] joints, int digit)
    {
        var scale = Vector3.Distance(joints[0], joints[9]);
        if (scale < 1e-6f) return 10f;
        return Vector3.Distance(joints[4], joints[8 + digit * 4]) / scale;
    }

    // Restore evidence-backed thumb opposition. Joint angles alone do not
    // preserve a tip contact after transferring between different limb ratios.
    // Only the thumb moves, and only if one specific fingertip is consistently
    // close in the measured 3D/2.5D track and the other fingertips are not.
    void FitThumbContact(HandRig rig, SignClipData clip, PoseFrame frame, Vector3[] points)
    {
        var digit = -1;
        float nearest = 10f, second = 10f;
        for (int k = 0; k < 4; ++k)
        {
            float g = TipGap(points, k);
            if (g < nearest) { second = nearest; nearest = g; digit = k; }
            else if (g < second) second = g;
        }
        if (digit < 0 || nearest > 0.27f || second - nearest < 0.08f) return;
        var at = System.Array.IndexOf(clip.frames, frame);
        if (at < 0) return;
        int votes = 0;
        for (int i = Mathf.Max(0, at - 2); i <= Mathf.Min(clip.frames.Length - 1, at + 2); ++i)
        {
            var candidate = clip.frames[i];
            if (candidate?.hands == null) continue;
            var h = BestHand(candidate.hands, rig.Left, candidate.pose);
            if (h?.landmarks == null || h.landmarks.Length < 21) continue;
            var q = HandSource(h, clip);
            float g = TipGap(q, digit);
            bool distinct = true;
            for (int k = 0; k < 4; ++k)
                if (k != digit && TipGap(q, k) < g + 0.06f) distinct = false;
            if (distinct && g < 0.23f) votes++;
        }
        if (votes < 3) return;
        float strength = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(0.27f, 0.12f, nearest));
        var targetChain = new[] { rig.Index, rig.Middle, rig.Ring, rig.Little }[digit];
        var targetAxes = new[] { rig.IndexAxis, rig.MiddleAxis, rig.RingAxis, rig.LittleAxis }[digit];
        var target = PadTip(targetChain, targetAxes, new[] { 1.17f, 1.10f, 1.07f, 1.05f }[digit]);
        var thumbTip = PadTip(rig.Thumb, rig.ThumbAxis, 0.79f);
        if (target == Vector3.zero || thumbTip == Vector3.zero) return;
        var gap = Vector3.Distance(target, thumbTip);
        // A real finger pad is not a zero-volume joint. Maintain a small
        // millimeter-scale separation, and reject grossly mismatched tracks.
        float clearance = Mathf.Clamp(rig.WristToKnuckle * 0.07f, 0.004f, 0.008f);
        if (gap <= clearance || gap > rig.WristToKnuckle * 1.20f) return;
        var goal = Vector3.Lerp(thumbTip, target + (thumbTip - target).normalized * clearance, strength);
        var before = new Quaternion[3];
        for (int j = 0; j < 3; ++j)
        {
            if (!rig.Thumb[j]) return;
            before[j] = rig.Thumb[j].localRotation;
        }
        // Bounded iterative correction, closest to the already fitted thumb
        // pose. Avoid an unrestricted IK solution that can dislocate the CMC.
        var maxChange = new[] { 30f, 24f, 14f };
        for (int iteration = 0; iteration < 5; ++iteration)
        {
            for (int j = 0; j < 3; ++j)
            {
                var bone = rig.Thumb[j];
                var from = PadTip(rig.Thumb, rig.ThumbAxis, 0.79f) - bone.position;
                var to = goal - bone.position;
                if (from.sqrMagnitude < 1e-8f || to.sqrMagnitude < 1e-8f) continue;
                var correction = Quaternion.FromToRotation(from.normalized, to.normalized);
                bone.rotation = Quaternion.RotateTowards(Quaternion.identity, correction, 12f) * bone.rotation;
                bone.localRotation = Quaternion.RotateTowards(before[j], bone.localRotation, maxChange[j] * strength);
            }
            if (Vector3.Distance(PadTip(rig.Thumb, rig.ThumbAxis, 0.79f), goal) < 0.002f) break;
        }
        // Keep the original pose if the small correction did not improve the
        // measured contact. This is not a synthetic sign-shape classifier.
        if (Vector3.Distance(PadTip(rig.Thumb, rig.ThumbAxis, 0.79f), target) >= gap)
            for (int j = 0; j < 3; ++j) rig.Thumb[j].localRotation = before[j];
    }

    void AimChain(Transform[] chain, Vector3[] axes, Vector3[] px, int start,
                  Vector3 fSigner, Vector3 nSigner, Vector3 sSigner,
                  Vector3 fWorld, Vector3 nWorld, Vector3 sWorld)
    {
        if (chain == null || axes == null) return;
        for (var i = 0; i < chain.Length; i++)
        {
            var bone = chain[i];
            if (!bone) continue;

            // Landmark segment that this bone stands for: thumb uses 1..4,
            // every finger uses its own five landmarks in order.
            var d = px[start + i + 1] - px[start + i];
            if (d.sqrMagnitude < 1e-8f) continue;

            // Express in the signer's palm frame, rebuild in the avatar's.
            var local = new Vector3(Vector3.Dot(d, sSigner), Vector3.Dot(d, fSigner), Vector3.Dot(d, nSigner));
            var worldDir = (sWorld * local.x + fWorld * local.y + nWorld * local.z).normalized;

            // Landmark segments specify a direction, not phalanx roll. Starting
            // from the previous frame lets unconstrained axial twist accumulate
            // until the finger visibly spirals. Aim each measured joint from its
            // own calibrated local rest rotation under the already-posed parent.
            if (restRotation.TryGetValue(bone, out var neutral)) bone.localRotation = neutral;
            var current = (bone.rotation * axes[i]).normalized;
            if (current.sqrMagnitude < 1e-8f) continue;

            // The interphalangeal joints of the four fingers are hinges, not
            // ball joints. Landmarks corrupted by occlusion can otherwise
            // turn a PIP sideways or bend a fingertip backwards by 90 degrees.
            // Derive the flex axis from this VRM's known flat palms-down
            // neutral pose; carry that axis with the already posed parent.
            // The MCP and thumb retain their multi-axis movement.
            if (start != 1 && i > 0 && restWorldRotation.TryGetValue(bone, out var restWorld))
            {
                var palmLocal = Quaternion.Inverse(restWorld) * -Space.up;
                var hingeLocal = Vector3.Cross(axes[i], palmLocal).normalized;
                var hingeWorld = bone.rotation * hingeLocal;
                var projected = Vector3.ProjectOnPlane(worldDir, hingeWorld);
                if (hingeLocal.sqrMagnitude > 1e-6f && projected.sqrMagnitude > 1e-6f)
                {
                    var flex = Vector3.SignedAngle(current, projected.normalized, hingeWorld);
                    flex = Mathf.Clamp(flex, i == 1 ? -8f : -5f, i == 1 ? 105f : 75f);
                    bone.rotation = Quaternion.AngleAxis(flex, hingeWorld) * bone.rotation;
                    continue;
                }
            }

            // Clamp each finger joint to anatomical limits so fingers stop
            // curling into the palm and intersecting each other. Joint index
            // 0 = MCP, 1 = PIP, 2 = DIP; the thumb follows the same pattern.
            var maxAngle = i == 0 ? 80f : i == 1 ? 100f : 70f;
            var angle = Vector3.Angle(current, worldDir);
            if (angle > maxAngle && angle > 1e-4f)
                worldDir = Vector3.Slerp(current, worldDir, maxAngle / angle).normalized;

            bone.rotation = Quaternion.FromToRotation(current, worldDir) * bone.rotation;
        }
    }

    // Body front profile in the avatar's own space, measured from the mesh
    // cross-sections (relY is height relative to Space.origin; W is the body
    // half-width and F is the front surface z offset from Space.origin).
    // The old capsule was a 16 cm cylinder from chest to hip and missed both
    // the wide pelvis and the narrow chest, so folded lap hands ended up
    // inside the trousers and fingers showed through the mesh.
    static readonly float[] BodyProfileY =
    {
        -0.65f, -0.55f, -0.45f, -0.40f, -0.35f, -0.315f, -0.268f, -0.218f,
        -0.168f, -0.118f, -0.068f, -0.018f, 0.032f, 0.082f, 0.132f, 0.207f,
        0.257f, 0.307f, 0.357f, 0.407f, 0.457f
    };
    static readonly float[] BodyProfileW =
    {
        0.17f, 0.181f, 0.182f, 0.181f, 0.182f, 0.166f, 0.145f, 0.132f,
        0.108f, 0.117f, 0.128f, 0.132f, 0.16f, 0.18f, 0.20f, 0.09f,
        0.09f, 0.111f, 0.114f, 0.113f, 0.10f
    };
    static readonly float[] BodyProfileF =
    {
        0.095f, 0.110f, 0.114f, 0.121f, 0.129f, 0.129f, 0.130f, 0.131f,
        0.133f, 0.145f, 0.153f, 0.148f, 0.117f, 0.076f, 0.043f, 0.025f,
        0.00f, 0.024f, 0.05f, 0.083f, 0.066f
    };

    static void BodyProfile(float relY, out float width, out float front)
    {
        if (relY <= BodyProfileY[0])
        {
            width = BodyProfileW[0];
            front = BodyProfileF[0];
            return;
        }
        for (var i = 1; i < BodyProfileY.Length; i++)
        {
            if (relY > BodyProfileY[i]) continue;
            var t = (relY - BodyProfileY[i - 1])
                  / Mathf.Max(1e-5f, BodyProfileY[i] - BodyProfileY[i - 1]);
            width = Mathf.Lerp(BodyProfileW[i - 1], BodyProfileW[i], t);
            front = Mathf.Lerp(BodyProfileF[i - 1], BodyProfileF[i], t);
            return;
        }
        width = BodyProfileW[BodyProfileW.Length - 1];
        front = BodyProfileF[BodyProfileF.Length - 1];
    }

    // Never let a wrist goal sit inside the torso, pelvis, thighs or head.
    // Push it forward onto the body's front surface (plus hand thickness) so
    // the hands sign in front of the body, not through it. A point behind the
    // body is still pushed radially by the old capsule so a hand behind the
    // back is not teleported to the front.
    Vector3 KeepOutOfTorso(Vector3 goal)
    {
        var torsoCenter = Space.origin + Vector3.up * 0.05f;
        var torsoRadius = 0.16f;
        var torsoHalfHeight = 0.45f;

        var toGoal = goal - torsoCenter;
        var planar = new Vector2(toGoal.x, toGoal.z);
        var planarDist = planar.magnitude;
        var vertical = Mathf.Abs(toGoal.y);

        if (planarDist < torsoRadius && vertical < torsoHalfHeight)
        {
            var pushDir = planarDist > 1e-4f ? planar / planarDist : Vector2.right;
            goal = torsoCenter + new Vector3(pushDir.x * torsoRadius, toGoal.y, pushDir.y * torsoRadius);
        }

        var rel = goal - Space.origin;
        var relY = Vector3.Dot(rel, Space.up);
        var lx = Vector3.Dot(rel, Space.right);
        var lz = Vector3.Dot(rel, Space.forward);
        BodyProfile(relY, out var width, out var front);
        if (width <= 1e-4f) return goal;
        var u = Mathf.Clamp01(Mathf.Abs(lx) / width);
        // Superellipse cross-section: broad and boxy like the mesh, not a
        // thin cylinder that cuts through the hip corners.
        var shape = Mathf.Pow(Mathf.Max(0f, 1f - u * u * u), 1f / 3f);
        var clearance = 0.065f;
        var minForward = front * shape + clearance;
        if (lz >= -0.08f && lz < minForward)
        {
            var deltaForward = minForward - lz;
            goal += Space.forward * deltaForward;
        }
        return goal;
    }

    public void RestoreRest()
    {
        foreach (var kv in restRotation)
            if (kv.Key) kv.Key.localRotation = kv.Value;
    }

    public void RecaptureRest()
    {
        foreach (var rig in new[] { Left, Right })
        {
            if (rig == null) continue;
            Vector3 side;
            PalmFrame(rig.Hand.position, rig.Index[0].position, rig.Middle[0].position, rig.Ring[0].position, rig.Little[0].position,
                      out rig.RestForward, out rig.RestNormal, out side);
            rig.RestHandRotation = rig.Hand.rotation;
        }
        restRotation.Clear();
        restPosition.Clear();
        restWorldRotation.Clear();
        foreach (var rig in new[] { Left, Right })
            if (rig != null)
            {
                foreach (var b in rig.Bones()) Remember(b);
                RememberArms(rig);
            }
    }

    static HumanBodyBones Parse(string name)
    {
        return (HumanBodyBones)System.Enum.Parse(typeof(HumanBodyBones), name, true);
    }
}
