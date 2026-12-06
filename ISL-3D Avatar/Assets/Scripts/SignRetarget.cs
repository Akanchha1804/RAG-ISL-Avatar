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
        FrameCount = clip.frames.Length;
        Fps = clip.fps > 0f ? clip.fps : 25f;
        PoseArmFrames = 0;
        IkArmFrames = 0;
        // Palm-normal continuity is per clip, never across clips.
        if (Left != null) Left.ForgetPalmSign();
        if (Right != null) Right.ForgetPalmSign();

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
                        slot[k] = BlendHand(slot[i - 1], slot[j], (float)(k - (i - 1)) / span, side);
                }
                i = j;
            }

            if (first <= MaxGapFill)
                for (var k = 0; k < first; k++) slot[k] = BlendHand(slot[first], slot[first], 1f, side);
            if (slot.Length - 1 - last <= MaxGapFill)
                for (var k = last + 1; k < slot.Length; k++) slot[k] = BlendHand(slot[last], slot[last], 1f, side);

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

    static HandFrame BlendHand(HandFrame a, HandFrame b, float t, string side)
    {
        return new HandFrame
        {
            hand_index = a.hand_index,
            handedness = string.IsNullOrEmpty(a.handedness) ? side : a.handedness,
            handedness_score = a.handedness_score,
            sideHint = side,
            landmarks = BlendPoints(a.landmarks, b.landmarks, t),
            // Blend the metric set only when both ends have it. Mixing a metric
            // frame with an image one would swap the source mid-gap, which moves
            // the hand further than the gap did.
            world = a.world != null && b.world != null ? BlendPoints(a.world, b.world, t) : null,
        };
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
                ApplyHand(Left, bestLeft, clip, frame.pose);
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
                ApplyHand(Right, bestRight, clip, frame.pose);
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

    void PoseArmOnly(HandRig rig, PoseFrameData pose, SignClipData clip)
    {
        if (rig == null || pose?.landmarks == null || pose.landmarks.Length < 17) return;
        var wrist = pose.landmarks[rig.Left ? 15 : 16];
        if (wrist == null) return;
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

    void ApplyHand(HandRig rig, HandFrame hand, SignClipData clip, PoseFrameData pose)
    {
        var px = new Vector3[21];
        for (var i = 0; i < 21; i++) px[i] = SignClip.ToPixels(hand.landmarks[i], clip.width, clip.height);

        // Orientation and finger directions come from the metric 3D set when the
        // clip has one. The image landmarks carry a z that is only weakly scaled —
        // measured at about a third of the metric depth — so fingertips aimed at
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
        // So a reversal is treated as a mirror, not as a turnover.
        var carry = HandRig.PalmSignContinuity && rig.LastPalmNormal.HasValue;
        if (carry && Vector3.Dot(nSigner, rig.LastPalmNormal.Value) < 0f)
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
        var delta = Quaternion.LookRotation(fWorld, palmUp)
                  * Quaternion.Inverse(Quaternion.LookRotation(rig.RestForward, rig.RestNormal));
        var handRotation = delta * rig.RestHandRotation;
        rig.Hand.rotation = ClampWrist(rig, handRotation);

        // --- fingers: transfer each direction through the palm frame --------
        AimChain(rig.Thumb, rig.ThumbAxis, h3, 1, fSigner, nSigner, sSigner, fWorld, nWorld, sWorld);
        AimChain(rig.Index, rig.IndexAxis, h3, 5, fSigner, nSigner, sSigner, fWorld, nWorld, sWorld);
        AimChain(rig.Middle, rig.MiddleAxis, h3, 9, fSigner, nSigner, sSigner, fWorld, nWorld, sWorld);
        AimChain(rig.Ring, rig.RingAxis, h3, 13, fSigner, nSigner, sSigner, fWorld, nWorld, sWorld);
        AimChain(rig.Little, rig.LittleAxis, h3, 17, fSigner, nSigner, sSigner, fWorld, nWorld, sWorld);
    }

    // Poses the arm from measured joints: put the wrist where the signer's wrist
    // was, relative to the body's midline, and bend the elbow toward the
    // signer's own elbow.
    //
    // Anchoring to the MIDLINE rather than to this arm's shoulder joint is what
    // makes the hands sit on the body the way the signer's did. MediaPipe's
    // shoulder landmarks sit on the outside of the signer's shoulders, 343 mm
    // apart on this corpus, while this avatar's shoulder joints are only 208 mm
    // apart - about 65 mm inboard each side, against a shoulder mesh that is
    // 400 mm across. Adding the signer's offset to the avatar's joint before
    // posing therefore pushed every hand 65 mm outboard of where it belonged,
    // relative to the body. That was previously masked with a lateral shrink
    // (shoulder joints 208/343 = 0.61), which also squashed the arms' lateral
    // spread: both elbows came out ~85 mm inside the signer's and the forearms
    // tucked into the torso, which is what made the arms read as short. Anchored
    // at the midpoint, the hand lands where the signer held it relative to their
    // body, and the arms keep their full spread.
    //
    // Lateral and vertical offset come from the wrist *pixel* against the
    // shoulder-midpoint pixel, scaled by the body's metres-per-pixel. Pose world
    // landmarks are metric, but their y is systematically flattened, so two
    // wrists a full hand apart on screen came out 17 mm apart in world and the
    // hands landed at the same height.
    //
    // Depth cannot be read from pixels at all. Reconstructing it as the third
    // side of a triangle from the pose's shoulder->wrist distance failed on
    // other clips: the pixel scale and the pose's own limb lengths disagree by a
    // few per cent, and whenever the screen-plane offset came out slightly
    // larger than that distance the square root clamped to zero, dropping the
    // hands into the torso. What transfers cleanly is the *angle* the pose puts
    // the arm at: atan(|z| / |xy|) is a ratio, so no absolute scale enters. The
    // pose's own z is flattened, which is why the measured angle is capped at 60
    // degrees rather than trusted to 90.
    bool TryArmFromPose(HandRig rig, PoseFrameData pose, SignClipData clip, Vector2 wristPx)
    {
        if (!rig.UpperArm || !rig.LowerArm || !rig.Hand) return false;
        if (!SignerArm(pose, rig.Left, out var shoulder, out var elbow, out var wrist)) return false;
        if (pose.landmarks == null || pose.landmarks.Length < 17 || clip == null) return false;
        if (!SignerShoulderMid(pose, rig.Left, out var mid, out var midPx, clip)) return false;

        var mpp = Space.bodyMetresPerPixel;
        if (mpp <= 0f) mpp = Space.metresPerPixel;

        // Signer's metres, image axes: x right, y down.
        var dx = (wristPx.x - midPx.x) * mpp;
        var dy = (wristPx.y - midPx.y) * mpp;
        var planar = Mathf.Sqrt(dx * dx + dy * dy);

        // Two independent lower bounds on the depth, and the larger wins.
        //
        // The triangle uses the pose's midline->wrist distance, which is the
        // most accurate when the pose is right: depth = sqrt(d^2 - planar^2).
        // Its failure mode is that d comes out a few per cent short on some
        // frames (pose x/y is only accurate to a couple of centimetres), the
        // square root clamps to zero, and the hand drops into the torso - which
        // is what happened on untouched clips.
        //
        // The angle estimate comes from the same pose's out-of-plane direction,
        // atan(|z| / |xy|). It cannot collapse, but its z is shallow, so it
        // under-reads and is capped at 60 degrees. It is therefore only a floor,
        // used when the triangle has nothing to say.
        var arm = wrist - mid;
        var distance = arm.magnitude;
        var fromTriangle = Mathf.Sqrt(Mathf.Max(0f, distance * distance - planar * planar));

        var armPlanar = Mathf.Sqrt(arm.x * arm.x + arm.y * arm.y);
        var angle = armPlanar > 1e-4f ? Mathf.Atan2(Mathf.Abs(arm.z), armPlanar) : 0f;
        angle = Mathf.Min(angle, 60f * Mathf.Deg2Rad);
        var fromAngle = planar * Mathf.Tan(angle);

        var depth = Mathf.Max(fromTriangle, fromAngle);
        if (arm.z < 0f) depth = -depth;

        var offset = new Vector3(dx, dy, depth);
        if (offset.sqrMagnitude < 1e-8f) return false;

        var goal = Space.shoulderMid + Space.ArmOffset(offset);
        goal = KeepOutOfTorso(goal);

        // Keep a visible bend instead of locking the elbow straight when the
        // signer's arm is comparatively shorter than this avatar's.
        var limit = rig.Reach * MaxReachFraction;
        var toGoal = goal - rig.UpperArm.position;
        if (toGoal.magnitude > limit) goal = rig.UpperArm.position + toGoal.normalized * limit;

        var pole = Space.ArmOffset(elbow - mid);
        ArmIK.Solve(rig.UpperArm, rig.LowerArm, rig.Hand, goal, pole);
        return true;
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

            var current = (bone.rotation * axes[i]).normalized;
            if (current.sqrMagnitude < 1e-8f) continue;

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

    // Never let a wrist goal sit inside the torso capsule. Push it out
    // radially from the body centre so the hands sign in front, not through,
    // the avatar's chest.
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
