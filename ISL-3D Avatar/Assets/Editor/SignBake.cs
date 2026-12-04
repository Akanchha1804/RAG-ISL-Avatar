// Bakes every recorded sentence clip into per-frame bone rotation JSON.
// Tools > ISL > Bake Sign Animations   writes one JSON per sentence to
// backend/animations/, ready for the three.js web player.
//
// Each JSON contains the avatar's local bone rotations for every frame, so the
// web player can replay the exact signed pose without Unity at runtime.
//
// The scene is left untouched: every bone is restored to rest when finished.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UniVRM10;

public static class SignBake
{
    const string OutRoot = "backend/animations";
    const string PoseFolder = "ISL_MediaPipe/output_landmarks_pose";
    const string HandFolder = "ISL_MediaPipe/output_landmarks";

    [MenuItem("Tools/ISL/Bake Sign Animations")]
    public static void BakeAll() => BakeClips(null);

    // Headless incremental rebuild, without deleting other baked animations:
    // ISL_BAKE_CLIPS=gloss_my,gloss_name Unity -batchmode -quit ...
    // -executeMethod SignBake.BakeSelected
    public static void BakeSelected()
    {
        var names = Environment.GetEnvironmentVariable("ISL_BAKE_CLIPS");
        if (string.IsNullOrWhiteSpace(names))
            throw new ArgumentException("ISL_BAKE_CLIPS must name the clips to rebuild");
        var selected = new HashSet<string>(names.Split(',').Select(n => n.Trim()), StringComparer.OrdinalIgnoreCase);
        BakeClips(selected);
    }

    static bool IsClip(string file)
    {
        var name = Path.GetFileNameWithoutExtension(file);
        return name.EndsWith("_landmarks", StringComparison.OrdinalIgnoreCase)
            || name.StartsWith("gloss_", StringComparison.OrdinalIgnoreCase);
    }

    static void BakeClips(HashSet<string> selected)
    {
        var root = Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));
        var outDir = Path.Combine(root, OutRoot);
        Directory.CreateDirectory(outDir);

        // Preserve separately reviewed alphabet clips: BakeAll only rebuilds
        // word/sentence animations and cannot recreate fingerspelling assets.
        if (selected == null)
        foreach (var f in Directory.GetFiles(outDir, "*.json"))
        {
            if (Path.GetFileName(f).StartsWith("fingerspell_", StringComparison.OrdinalIgnoreCase)) continue;
            File.Delete(f);
        }

        var instance = UnityEngine.Object.FindFirstObjectByType<Vrm10Instance>();
        if (!instance)
        {
            // Load the VRM from file so batch mode has an avatar to drive.
            var vrmAsset = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/model_isl.vrm");
            if (!vrmAsset)
            {
                Debug.LogError("[SignBake] no Vrm10Instance and Assets/model_isl.vrm not found");
                return;
            }
            var go = GameObject.Instantiate(vrmAsset);
            go.name = "ISL Avatar";
            instance = go.GetComponent<Vrm10Instance>();
            if (!instance) instance = go.GetComponentInChildren<Vrm10Instance>();
            if (!instance)
            {
                Debug.LogError("[SignBake] loaded VRM but no Vrm10Instance component");
                return;
            }
        }

        var animator = instance.GetComponent<Animator>();
        var animatorWasEnabled = animator != null && animator.enabled;
        if (animator != null) animator.enabled = false;

        var skinned = instance.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        var offscreenBefore = new bool[skinned.Length];
        for (var i = 0; i < skinned.Length; i++) offscreenBefore[i] = skinned[i].updateWhenOffscreen;

        var baked = 0;
        var failed = 0;

        // --- 1) Sentence clips with body pose (accurate arms) ---
        var poseDir = Path.Combine(root, PoseFolder);
        if (Directory.Exists(poseDir))
        {
            foreach (var file in Directory.GetFiles(poseDir, "*.json").Where(IsClip).OrderBy(f => f))
            {
                if (selected != null && !selected.Contains(Path.GetFileNameWithoutExtension(file))) continue;
                var ok = BakeClip(instance, file, outDir, skinned, ref baked, ref failed);
                if (!ok) failed++;
            }
        }

        // --- 2) Remaining clips from the hand folder (no pose, IK arms) ---
        // Includes sentence clips without pose and per-gloss clips (gloss_*.json).
        var handDir = Path.Combine(root, HandFolder);
        if (Directory.Exists(handDir))
        {
            var poseNames = new HashSet<string>();
            if (Directory.Exists(poseDir))
                foreach (var f in Directory.GetFiles(poseDir, "*.json")) poseNames.Add(Path.GetFileNameWithoutExtension(f));

            foreach (var file in Directory.GetFiles(handDir, "*.json").OrderBy(f => f))
            {
                var name = Path.GetFileNameWithoutExtension(file);
                if (selected != null && !selected.Contains(name)) continue;
                if (poseNames.Contains(name)) continue; // already baked from pose folder
                // Only sentence clips (*_landmarks.json) and gloss clips (gloss_*.json).
                if (!name.EndsWith("_landmarks", StringComparison.OrdinalIgnoreCase)
                    && !name.StartsWith("gloss_", StringComparison.OrdinalIgnoreCase)) continue;
                BakeClip(instance, file, outDir, skinned, ref baked, ref failed);
            }
        }

        for (var i = 0; i < skinned.Length; i++) skinned[i].updateWhenOffscreen = offscreenBefore[i];
        if (animator != null) animator.enabled = animatorWasEnabled;

        // Restore rest pose and leave the scene clean.
        var rigTmp = new SignRig(instance);
        rigTmp.RestoreRest();
        PrefabHygiene.StripBoneRotations(instance.gameObject);
        SceneView.RepaintAll();
        EditorApplication.QueuePlayerLoopUpdate();

        Debug.Log("[SignBake] baked " + baked + " animations, " + failed + " failed -> " + outDir);
    }

    static bool BakeClip(Vrm10Instance instance, string clipPath, string outDir,
                         SkinnedMeshRenderer[] skinned, ref int baked, ref int failed)
    {
        string error;
        var clip = SignClip.Load(clipPath, out error);
        if (clip == null)
        {
            Debug.LogWarning("[SignBake] skip " + clipPath + ": " + error);
            failed++;
            return false;
        }

        var rig = new SignRig(instance);
        rig.Calibrate(clip);
        if (rig.Left == null || rig.Right == null)
        {
            Debug.LogWarning("[SignBake] skip " + clipPath + ": hands missing");
            failed++;
            return false;
        }

        // Bridge detector dropouts before a single frame is retargeted: the
        // calibration above must see only measured hands, but the pose loop must
        // not see the hand freeze and snap. See SignRetarget.FillHandGaps.
        SignRig.FillHandGaps(clip, out var leftHasHand, out var rightHasHand);

        var sentenceName = Path.GetFileNameWithoutExtension(clipPath);
        if (sentenceName.EndsWith("_landmarks", StringComparison.OrdinalIgnoreCase))
            sentenceName = sentenceName.Substring(0, sentenceName.Length - "_landmarks".Length);

        var framesOut = new List<FramePose>();
        for (var i = 0; i < clip.frames.Length; i++)
        {
            rig.Apply(clip.frames[i], clip);
            framesOut.Add(MakeFramePose(i, rig));
        }

        // A hand that was gone long enough that bridging would be invention comes
        // back to a pose it has not had for a while, so it would land on the new
        // orientation in a single frame. Ease it in instead: 200 ms is short
        // enough that the hand still reads as arriving, and long enough that it
        // is a movement rather than a pop. Same for the arm, which was being
        // placed from the body pose while the hand was away.
        var ramp = Mathf.Max(1, Mathf.RoundToInt(0.2f * (clip.fps > 0f ? clip.fps : 25f)));
        EaseHandReentry(framesOut, leftHasHand, "Left", ramp);
        EaseHandReentry(framesOut, rightHasHand, "Right", ramp);

        var payload = new AnimationPayload
        {
            sentence = sentenceName,
            fps = clip.fps > 0f ? clip.fps : 25f,
            frameCount = clip.frames.Length,
            duration = clip.frames.Length / (clip.fps > 0f ? clip.fps : 25f),
            hasPose = clip.has_pose,
            frames = framesOut.ToArray()
        };

        var json = JsonUtility.ToJson(payload, true);
        var outPath = Path.Combine(outDir, "anim_" + sentenceName + ".json");
        File.WriteAllBytes(outPath, System.Text.Encoding.UTF8.GetBytes(json));

        rig.RestoreRest();
        baked++;
        Debug.Log("[SignBake] " + sentenceName + "  " + clip.frames.Length + " frames"
                  + (clip.has_pose ? " [pose]" : " [ik]"));
        return true;
    }

    static FramePose MakeFramePose(int index, SignRig rig)
    {
        var bones = new List<BoneRotationEntry>();

        AddBone(bones, rig.Left, "Left");
        AddBone(bones, rig.Right, "Right");

        return new FramePose { frame = index, bones = bones.ToArray() };
    }

    static void AddBone(List<BoneRotationEntry> bones, HandRig rig, string side)
    {
        if (rig == null) return;

        // Arm bones.
        Add(bones, side + "UpperArm", rig.UpperArm);
        Add(bones, side + "LowerArm", rig.LowerArm);
        Add(bones, side + "Hand", rig.Hand);

        // Finger chains.
        AddChain(bones, side + "Thumb", rig.Thumb, rig.ThumbAxis);
        AddChain(bones, side + "Index", rig.Index, rig.IndexAxis);
        AddChain(bones, side + "Middle", rig.Middle, rig.MiddleAxis);
        AddChain(bones, side + "Ring", rig.Ring, rig.RingAxis);
        AddChain(bones, side + "Little", rig.Little, rig.LittleAxis);
    }

    static void Add(List<BoneRotationEntry> bones, string name, Transform t)
    {
        if (!t) return;
        bones.Add(new BoneRotationEntry { name = name, rotation = VrmFrame(t.localRotation) });
    }

    static void AddChain(List<BoneRotationEntry> bones, string prefix,
                         Transform[] chain, Vector3[] axes)
    {
        if (chain == null) return;
        for (var i = 0; i < chain.Length; i++)
        {
            if (!chain[i]) continue;
            bones.Add(new BoneRotationEntry { name = prefix + (i + 1), rotation = VrmFrame(chain[i].localRotation) });
        }
    }

    // Ease one side back in wherever it reappears after an unbridgeable gap.
    // The pose it comes back to is a real detection, so only the frames leading
    // up to it are blended - the end state is untouched and no measured motion
    // is replaced.
    static void EaseHandReentry(List<FramePose> frames, bool[] has, string side, int ramp)
    {
        if (frames == null || has == null) return;
        for (var i = 1; i < has.Length && i < frames.Count; i++)
        {
            if (!has[i] || has[i - 1]) continue;
            var hold = frames[i - 1];
            for (var k = 0; k < ramp && i + k < frames.Count; k++)
            {
                var t = (k + 1f) / (ramp + 1f);
                var target = frames[i + k];
                foreach (var bone in target.bones)
                {
                    if (bone == null || !bone.name.StartsWith(side, StringComparison.Ordinal)) continue;
                    var from = FindBone(hold.bones, bone.name);
                    if (from == null) continue;
                    // The stored components are already in the VRM frame. Slerp
                    // is an isometry there, and Quaternion.Slerp takes the short
                    // arc, so no frame conversion is needed for a blend.
                    var a = new Quaternion(from.rotation.x, from.rotation.y, from.rotation.z, from.rotation.w);
                    var b = new Quaternion(bone.rotation.x, bone.rotation.y, bone.rotation.z, bone.rotation.w);
                    bone.rotation = new QuaternionRotation(Quaternion.Slerp(a, b, t));
                }
            }
        }
    }

    static BoneRotationEntry FindBone(BoneRotationEntry[] bones, string name)
    {
        if (bones == null) return null;
        foreach (var bone in bones)
            if (bone != null && bone.name == name) return bone;
        return null;
    }

    // Unity local rotation -> the VRM/glTF node's local rotation.
    //
    // Unity is left-handed (X right, Y up, Z forward); glTF is right-handed.
    // For this model the conversion is a 180 deg rotation about X applied to
    // every bone's frame, which in quaternion components is (x, -y, -z, w).
    //
    // This is not a fitted correction. Applied to all 36 bones of the unposed
    // model it reproduces the glTF rest rotations to within float noise (worst
    // 0.09 deg), which is what identifies it as the frame change itself.
    //
    // Baking it here rather than converting in the web player keeps one source
    // of truth: the JSON is in the skeleton's own frame, so three.js applies it
    // directly and the Python evaluators can forward-kinematics it directly.
    //
    // Omitting it is invisible to any angle-based check - a rigid rotation
    // preserves every joint angle, so handshapes still scored 4.8 deg MAE - but
    // it put every arm 180 deg about X from where the signer had it: hands
    // above the shoulders instead of at the chest, and palms facing the wrong
    // way. That was the "the sign is not correct" defect.
    static QuaternionRotation VrmFrame(Quaternion q)
    {
        return new QuaternionRotation(new Quaternion(q.x, -q.y, -q.z, q.w));
    }

    [Serializable]
    public class AnimationPayload
    {
        public string sentence;
        public float fps;
        public int frameCount;
        public float duration;
        public bool hasPose;
        public FramePose[] frames;
    }

    [Serializable]
    public class FramePose
    {
        public int frame;
        public BoneRotationEntry[] bones;
    }

    [Serializable]
    public class BoneRotationEntry
    {
        public string name;
        public QuaternionRotation rotation;
    }

    [Serializable]
    public struct QuaternionRotation
    {
        public float x, y, z, w;
        public QuaternionRotation(Quaternion q) { x = q.x; y = q.y; z = q.z; w = q.w; }
    }
}
