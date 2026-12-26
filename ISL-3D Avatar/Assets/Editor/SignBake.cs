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
    const string FingerspellPoseFolder = "ISL_MediaPipe/output_landmarks_pose_fingerspell";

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

    // The alphabet has its own source folder and its own output prefix. It must
    // never be baked from the word-sign tree: the only single-letter gloss in
    // that tree is the pronoun I, which is not the letter I.
    [MenuItem("Tools/ISL/Bake Fingerspelling Animations")]
    public static void BakeFingerspelling() => BakeFingerspellingClips(null);

    public static void BakeFingerspellingSelected()
    {
        var names = Environment.GetEnvironmentVariable("ISL_BAKE_FINGERSPELL");
        if (string.IsNullOrWhiteSpace(names))
            throw new ArgumentException("ISL_BAKE_FINGERSPELL must name the clips to rebuild");
        var selected = new HashSet<string>(names.Split(',').Select(n => n.Trim()), StringComparer.OrdinalIgnoreCase);
        BakeFingerspellingClips(selected);
    }

    static void BakeFingerspellingClips(HashSet<string> selected)
    {
        var root = Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));
        var outDir = Path.Combine(root, OutRoot);
        Directory.CreateDirectory(outDir);
        var poseDir = Path.Combine(root, FingerspellPoseFolder);
        if (!Directory.Exists(poseDir))
        {
            Debug.LogError("[SignBake] missing fingerspelling source folder: " + poseDir);
            return;
        }

        foreach (var pattern in new[] { "fingerspell_*.json.tmp", "anim_fingerspell_*.json.tmp" })
        {
            foreach (var staging in Directory.GetFiles(outDir, pattern))
            {
                try { File.Delete(staging); } catch (IOException) { }
            }
        }

        var instance = UnityEngine.Object.FindFirstObjectByType<Vrm10Instance>();
        if (!instance)
        {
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
        var written = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var aborted = false;

        try
        {
            foreach (var file in Directory.GetFiles(poseDir, "fingerspell_*.json").OrderBy(f => f))
            {
                var name = Path.GetFileNameWithoutExtension(file);
                // Only fingerspell_a .. fingerspell_z. A metadata sidecar must
                // not be mistaken for a clip.
                if (name.Length != 13
                    || !name.StartsWith("fingerspell_", StringComparison.OrdinalIgnoreCase)
                    || name[12] < 'a' || name[12] > 'z')
                    continue;
                if (selected != null && !selected.Contains(name)) continue;
                if (!HasFreeSpace(outDir, out var spaceError))
                {
                    Debug.LogError("[SignBake] stop before " + file + ": " + spaceError);
                    aborted = true;
                    break;
                }
                // The alphabet uses its own file name so the manifest can
                // require fingerspell_<letter>.json exactly, independently of
                // every anim_gloss_* word clip.
                BakeClip(instance, file, outDir, skinned, written, ref baked, ref failed,
                         outputName: name);
            }
        }
        finally
        {
            for (var i = 0; i < skinned.Length; i++) skinned[i].updateWhenOffscreen = offscreenBefore[i];
            if (animator != null) animator.enabled = animatorWasEnabled;

            var rigTmp = new SignRig(instance);
            rigTmp.RestoreRest();
            PrefabHygiene.StripBoneRotations(instance.gameObject);
            SceneView.RepaintAll();
            EditorApplication.QueuePlayerLoopUpdate();
        }

        Debug.Log("[SignBake] baked " + baked + " fingerspelling animations, "
                  + failed + " failed" + (aborted ? " (stopped early)" : "") + " -> " + outDir);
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
        // Selected-only QA staging: keep live clips untouched until review.
        var stage = Environment.GetEnvironmentVariable("ISL_BAKE_STAGE");
        if (!string.IsNullOrWhiteSpace(stage))
        {
            if (selected == null) throw new InvalidOperationException("Staging requires selected clips");
            var allowed = Path.GetFullPath(Path.Combine(root, ".bake-temp")) + Path.DirectorySeparatorChar;
            var candidate = Path.GetFullPath(Path.Combine(root, stage));
            if (!candidate.StartsWith(allowed, StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException("Stage directory must be inside .bake-temp");
            outDir = candidate;
        }
        Directory.CreateDirectory(outDir);

        // Never delete valid outputs at the start of a bake. A cancelled or
        // failed run must leave the previous corpus intact; only our own
        // staging files are safe to remove here. Stale final outputs are
        // pruned after a completely successful full bake, below.
        foreach (var staging in Directory.GetFiles(outDir, "anim_*.json.tmp"))
        {
            try { File.Delete(staging); } catch (IOException) { }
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
        var written = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var aborted = false;
        var poseDir = Path.Combine(root, PoseFolder);
        var handDir = Path.Combine(root, HandFolder);
        var sourcesComplete = Directory.Exists(poseDir) && Directory.Exists(handDir);

        try
        {
            // --- 1) Sentence clips with body pose (accurate arms) ---
            if (Directory.Exists(poseDir))
            {
                foreach (var file in Directory.GetFiles(poseDir, "*.json").Where(IsClip).OrderBy(f => f))
                {
                    if (selected != null && !selected.Contains(Path.GetFileNameWithoutExtension(file))) continue;
                    if (!HasFreeSpace(outDir, out var poseSpaceError))
                    {
                        Debug.LogError("[SignBake] stop before " + file + ": " + poseSpaceError);
                        aborted = true;
                        break;
                    }
                    // Human-reviewed animation overrides are separate from raw
                    // detections, so a curated repair never rewrites source data.
                    var reviewed = Path.Combine(root, "ISL_MediaPipe/output_landmarks_pose_reviewed", Path.GetFileName(file));
                    var source = File.Exists(reviewed) ? reviewed : file;
                    if (source != file) Debug.Log("[SignBake] using reviewed animation source " + Path.GetFileName(reviewed));
                    BakeClip(instance, source, outDir, skinned, written, ref baked, ref failed);
                }
            }

            // --- 2) Remaining clips from the hand folder (no pose, IK arms) ---
            // Includes sentence clips without pose and per-gloss clips (gloss_*.json).
            if (!aborted)
            {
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
                        if (!HasFreeSpace(outDir, out var handSpaceError))
                        {
                            Debug.LogError("[SignBake] stop before " + file + ": " + handSpaceError);
                            aborted = true;
                            break;
                        }
                        BakeClip(instance, file, outDir, skinned, written, ref baked, ref failed);
                    }
                }
            }
        }
        finally
        {
            for (var i = 0; i < skinned.Length; i++) skinned[i].updateWhenOffscreen = offscreenBefore[i];
            if (animator != null) animator.enabled = animatorWasEnabled;

            // Restore the rest pose even if a clip threw or disk-space monitoring
            // stopped the run, so the scene is never left in a baked state.
            var rigTmp = new SignRig(instance);
            rigTmp.RestoreRest();
            PrefabHygiene.StripBoneRotations(instance.gameObject);
            SceneView.RepaintAll();
            EditorApplication.QueuePlayerLoopUpdate();
        }

        // Only a complete, successful full bake may remove outputs that no
        // longer have a source clip. Partial, failed, or cancelled runs keep
        // every previous valid animation. Require both source folders and at
        // least one successful clip so an empty or misconfigured source tree
        // can never wipe the corpus.
        if (selected == null && !aborted && failed == 0 && baked > 0 && sourcesComplete)
        {
            foreach (var file in Directory.GetFiles(outDir, "anim_*.json"))
            {
                // anim_rest.json comes from backend/make_idle_pose.py, not from
                // a landmark/gloss source, so it is not stale bake output.
                var fileName = Path.GetFileName(file);
                if (string.Equals(fileName, "anim_rest.json", StringComparison.OrdinalIgnoreCase))
                    continue;
                // The alphabet is a separate source tree. A full word-sign bake
                // must not delete letters it does not produce.
                if (fileName.StartsWith("anim_fingerspell_", StringComparison.OrdinalIgnoreCase))
                    continue;
                if (written.Contains(fileName)) continue;
                try { File.Delete(file); } catch (IOException) { }
            }
        }

        Debug.Log("[SignBake] baked " + baked + " animations, " + failed + " failed -> " + outDir);
    }

    static bool BakeClip(Vrm10Instance instance, string clipPath, string outDir,
                         SkinnedMeshRenderer[] skinned, HashSet<string> written,
                         ref int baked, ref int failed, string outputName = null)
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
        try
        {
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
                rig.ApplyFrame(i, clip);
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
            EasePalmDiscontinuities(framesOut, "Left", ramp);
            EasePalmDiscontinuities(framesOut, "Right", ramp);
            StabilizeWristTracks(framesOut, clip);
            StabilizeFingerTracks(framesOut, clip.fps > 0f ? clip.fps : 25f);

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
            var fileName = string.IsNullOrEmpty(outputName)
                ? "anim_" + sentenceName + ".json"
                : outputName + ".json";
            var outPath = Path.Combine(outDir, fileName);
            WriteJsonAtomic(outPath, json);
            written.Add(Path.GetFileName(outPath));

            baked++;
            Debug.Log("[SignBake] " + sentenceName + "  " + clip.frames.Length + " frames"
                      + (clip.has_pose ? " [pose]" : " [ik]"));
            return true;
        }
        catch (Exception ex)
        {
            // One bad clip must not abort the batch or leave a half-written file.
            Debug.LogError("[SignBake] failed " + clipPath + ": " + ex.Message);
            failed++;
            return false;
        }
        finally
        {
            rig.RestoreRest();
        }
    }

    static void WriteJsonAtomic(string outPath, string json)
    {
        var tmpPath = outPath + ".tmp";
        var bytes = System.Text.Encoding.UTF8.GetBytes(json);
        try
        {
            File.WriteAllBytes(tmpPath, bytes);
            if (File.Exists(outPath))
            {
                try
                {
                    File.Replace(tmpPath, outPath, null);
                }
                catch (IOException)
                {
                    // Some filesystems do not support Replace; still never
                    // expose a partially written final file.
                    File.Copy(tmpPath, outPath, true);
                    File.Delete(tmpPath);
                }
            }
            else
            {
                File.Move(tmpPath, outPath);
            }
        }
        catch
        {
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch (IOException) { }
            throw;
        }
    }

    static bool HasFreeSpace(string outDir, out string error)
    {
        // A monitor writes this flag when a hard floor is crossed. Stop
        // scheduling new clips instead of being killed in the middle of one.
        var projectRoot = Path.GetFullPath(Path.Combine(outDir, "..", ".."));
        var stopFlag = Path.Combine(projectRoot, ".storage-logs", "STOP");
        if (File.Exists(stopFlag))
        {
            error = "storage stop flag present: " + stopFlag;
            return false;
        }

        var projectDrive = Path.GetPathRoot(Path.GetFullPath(outDir));
        var userDrive = Path.GetPathRoot(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile));
        var checks = new List<(string Root, double Floor)>();
        if (!string.IsNullOrEmpty(projectDrive)) checks.Add((projectDrive, 50.0));
        if (!string.IsNullOrEmpty(userDrive)
            && !checks.Any(c => string.Equals(c.Root, userDrive, StringComparison.OrdinalIgnoreCase)))
            checks.Add((userDrive, 15.0));

        foreach (var check in checks)
        {
            try
            {
                var drive = new DriveInfo(check.Root);
                if (!drive.IsReady)
                {
                    error = check.Root + " is not ready";
                    return false;
                }
                var freeGb = drive.AvailableFreeSpace / (1024.0 * 1024.0 * 1024.0);
                if (freeGb < check.Floor)
                {
                    error = string.Format("{0} has {1:F1} GB free; need at least {2:F0} GB",
                        check.Root, freeGb, check.Floor);
                    return false;
                }
            }
            catch (Exception ex)
            {
                error = check.Root + ": " + ex.Message;
                return false;
            }
        }

        error = null;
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
    // The frames leading up to the reappearance have no hand detection for
    // this side (the hand bones hold their last local pose there), so those are
    // the only frames that may be blended. The reappearance frame itself is a
    // measurement and every measured frame after it is left untouched.
    //
    // Only the hand and finger locals are eased. Those frames' arms already
    // come from the body pose, and pulling the arm toward the next frame would
    // take it off the measured arm path. Blending local rotations against a
    // fixed earlier pose was also what produced >150 deg single-frame hand
    // snaps: the parent arm rotates between the two frames, so the same local
    // slerp follows a different world arc every frame. Spreading the held-to-
    // measured delta evenly over the gap frames plus the arrival step keeps
    // each local step at 1/(ramp+1) of the pop and lands exactly on the
    // measured reappearance pose.
    static void EaseHandReentry(List<FramePose> frames, bool[] has, string side, int ramp)
    {
        if (frames == null || has == null || ramp < 1) return;
        for (var i = 1; i < has.Length && i < frames.Count; i++)
        {
            if (!has[i] || has[i - 1]) continue;
            var target = frames[i];
            var start = Mathf.Max(0, i - ramp);
            var span = i - start + 1;
            for (var k = start; k < i; k++)
            {
                // Never blend a measured frame, even if ramp exceeds the
                // unbridgeable gap at a high frame rate.
                if (has[k]) continue;
                var t = (k - start + 1f) / span;
                var pose = frames[k];
                foreach (var bone in pose.bones)
                {
                    if (bone == null || !bone.name.StartsWith(side, StringComparison.Ordinal)) continue;
                    // UpperArm / LowerArm stay on the body pose.
                    if (bone.name.EndsWith("Arm", StringComparison.Ordinal)) continue;
                    var to = FindBone(target.bones, bone.name);
                    if (to == null) continue;
                    // The stored components are already in the VRM frame. Slerp
                    // is an isometry there, and Quaternion.Slerp takes the short
                    // arc, so no frame conversion is needed for a blend.
                    var a = new Quaternion(bone.rotation.x, bone.rotation.y, bone.rotation.z, bone.rotation.w);
                    var b = new Quaternion(to.rotation.x, to.rotation.y, to.rotation.z, to.rotation.w);
                    bone.rotation = new QuaternionRotation(Quaternion.Slerp(a, b, t));
                }
            }
        }
    }

    // At 25 fps, a >100-degree wrist-local jump in one frame is a tracking
    // discontinuity, not readable signing motion. Keep the measured poses on
    // both sides and spread the rotation across at most 200 ms. Smooth the
    // hand and fingers together so the palm does not turn underneath a fixed
    // handshape; do not modify any upper/lower-arm bone or clip timing.
    static void EasePalmDiscontinuities(List<FramePose> frames, string side, int ramp)
    {
        if (frames == null || frames.Count < 3) return;
        var radius = Mathf.Max(1, ramp / 2);
        var handName = side + "Hand";
        var jumps = new List<int>();
        for (var i = 1; i < frames.Count; i++)
        {
            var from = FindBone(frames[i - 1].bones, handName);
            var to = FindBone(frames[i].bones, handName);
            if (from == null || to == null) continue;
            if (Quaternion.Angle(AsQuaternion(from), AsQuaternion(to)) > 100f) jumps.Add(i);
        }
        for (var j = 0; j < jumps.Count; j++)
        {
            var start = Mathf.Max(0, jumps[j] - radius - 1);
            var end = Mathf.Min(frames.Count - 1, jumps[j] + radius);
            while (j + 1 < jumps.Count && jumps[j + 1] - radius - 1 <= end)
            {
                j++;
                end = Mathf.Min(frames.Count - 1, jumps[j] + radius);
            }
            for (var k = start + 1; k < end; k++)
            {
                var t = (k - start) / (float)(end - start);
                foreach (var bone in frames[k].bones)
                {
                    if (bone == null || !bone.name.StartsWith(side, StringComparison.Ordinal)
                        || bone.name.EndsWith("Arm", StringComparison.Ordinal)) continue;
                    var a = FindBone(frames[start].bones, bone.name);
                    var b = FindBone(frames[end].bones, bone.name);
                    if (a == null || b == null) continue;
                    bone.rotation = new QuaternionRotation(Quaternion.Slerp(AsQuaternion(a), AsQuaternion(b), t));
                }
            }
        }
    }

    // MediaPipe's per-frame finger estimates can oscillate around an otherwise
    // held handshape. Work on local bone rotations (not world-space wrist or
    // elbow) and use a centred filter, so a held sign does not lag behind the
    // recorded movement. Fast intentional transitions are preserved; only
    // isolated reversals and low-motion neighbourhoods are damped.
    static void StabilizeFingerTracks(List<FramePose> frames, float fps)
    {
        if (frames == null || frames.Count < 3) return;
        foreach (var first in frames[0].bones)
        {
            if (first == null || first.name.EndsWith("Arm", StringComparison.Ordinal)
                || first.name.EndsWith("Hand", StringComparison.Ordinal)) continue;
            var bones = new BoneRotationEntry[frames.Count];
            var original = new Quaternion[frames.Count];
            var filtered = new Quaternion[frames.Count];
            bool complete = true;
            for (var i = 0; i < frames.Count; i++)
            {
                bones[i] = FindBone(frames[i].bones, first.name);
                if (bones[i] == null) { complete = false; break; }
                original[i] = AsQuaternion(bones[i]);
                filtered[i] = original[i];
            }
            if (!complete) continue;
            for (var i = 1; i < original.Length - 1; i++)
            {
                var before = original[i - 1];
                var current = original[i];
                var after = original[i + 1];
                var approach = Quaternion.Angle(before, current);
                var depart = Quaternion.Angle(current, after);
                var across = Quaternion.Angle(before, after);
                var midpoint = Quaternion.Slerp(before, after, 0.5f);
                var reversal = Mathf.Min(approach, depart);
                if (reversal > 12f && across < Mathf.Min(20f, 0.65f * reversal))
                {
                    // Both neighbours agree but this one frame jumps away and
                    // returns: a detector spike, not a measured transition.
                    filtered[i] = midpoint;
                }
                else if (across < 24f && Mathf.Max(approach, depart) < 35f)
                {
                    // A small symmetric correction of local vibration; zero
                    // phase delay and much lighter than averaging a whole sign.
                    filtered[i] = Quaternion.Slerp(current, midpoint, 0.6f);
                }
            }
            // Bounded, bidirectional rate limiting after spike rejection.
            // A 146-degree PIP change in a 40 ms source frame is not useful
            // motion. A generous 700 degrees/s ceiling preserves fast
            // gestures; filtering from both directions reduces phase lag.
            // Restrict this to fingers: do not move contact wrists or arms.
            var maxStep = Mathf.Clamp(700f / Mathf.Max(1f, fps), 10f, 55f);
            var forward = (Quaternion[])filtered.Clone();
            var backward = (Quaternion[])filtered.Clone();
            for (var i = 1; i < forward.Length; i++)
                forward[i] = Quaternion.RotateTowards(forward[i - 1], forward[i], maxStep);
            for (var i = backward.Length - 2; i >= 0; i--)
                backward[i] = Quaternion.RotateTowards(backward[i + 1], backward[i], maxStep);
            for (var i = 0; i < filtered.Length; i++)
                filtered[i] = Quaternion.Slerp(forward[i], backward[i], 0.5f);
            for (var i = 1; i < filtered.Length; i++)
                filtered[i] = Quaternion.RotateTowards(filtered[i - 1], filtered[i], maxStep);
            for (var i = 0; i < filtered.Length; i++)
                bones[i].rotation = new QuaternionRotation(filtered[i]);
        }
    }

    // A wrist can flip the entire hand even when all finger channels are
    // smooth. Limit abrupt rotations outside reviewed contact holds, which
    // remain exact anchors of the source-verified gesture constraint.
    static void StabilizeWristTracks(List<FramePose> frames, SignClipData clip)
    {
        if (frames == null || frames.Count < 3) return;
        float maxStep = Mathf.Clamp(900f / Mathf.Max(1f, clip.fps > 0f ? clip.fps : 25f), 10f, 65f);
        var anchor = new bool[frames.Count];
        if (clip.reviewed_support_gestures != null)
            foreach (var gesture in clip.reviewed_support_gestures)
                if (gesture?.contact != null && gesture.contact.Length == 4)
                    for (var i = Mathf.Max(0,gesture.contact[1]); i <= Mathf.Min(frames.Count-1,gesture.contact[2]); i++)
                        anchor[i] = true;
        if (clip.reviewed_palm_contacts != null)
            foreach (var contact in clip.reviewed_palm_contacts)
                if (contact?.phase != null && contact.phase.Length == 4)
                    for (var i = Mathf.Max(0,contact.phase[1]); i <= Mathf.Min(frames.Count-1,contact.phase[2]); i++) anchor[i] = true;
        if (clip.reviewed_thumbs_up != null)
            foreach (var gesture in clip.reviewed_thumbs_up)
                if (gesture?.phase != null && gesture.phase.Length == 4)
                    for (var i = Mathf.Max(0, gesture.phase[1]); i <= Mathf.Min(frames.Count - 1, gesture.phase[2]); i++) anchor[i] = true;
        foreach (var name in new[] { "LeftHand", "RightHand" })
        {
            var bones = new BoneRotationEntry[frames.Count];
            var original = new Quaternion[frames.Count];
            bool complete = true;
            for (var i = 0; i < frames.Count; i++)
            {
                bones[i] = FindBone(frames[i].bones,name);
                if (bones[i] == null) { complete = false; break; }
                original[i] = AsQuaternion(bones[i]);
            }
            if (!complete) continue;
            var filtered = (Quaternion[])original.Clone();
            for (var i = 1; i < original.Length-1; i++)
            {
                if (anchor[i]) continue;
                var a = original[i-1]; var b = original[i]; var c = original[i+1];
                float change = Mathf.Min(Quaternion.Angle(a,b),Quaternion.Angle(b,c));
                if (change > 22f && Quaternion.Angle(a,c) < Mathf.Min(35f,change*0.65f))
                    filtered[i] = Quaternion.Slerp(a,c,0.5f);
                else if (Quaternion.Angle(a,c) < 22f && change < 20f)
                    filtered[i] = Quaternion.Slerp(b,Quaternion.Slerp(a,c,0.5f),0.25f);
            }
            var forward = (Quaternion[])filtered.Clone();
            var backward = (Quaternion[])filtered.Clone();
            for (var i = 1; i < forward.Length; i++)
                if (!anchor[i]) forward[i] = Quaternion.RotateTowards(forward[i-1],forward[i],maxStep);
            for (var i = backward.Length-2; i >= 0; i--)
                if (!anchor[i]) backward[i] = Quaternion.RotateTowards(backward[i+1],backward[i],maxStep);
            for (var i=0; i < bones.Length; i++)
                if (!anchor[i]) bones[i].rotation = new QuaternionRotation(Quaternion.Slerp(forward[i],backward[i],0.5f));
        }
    }


    static Quaternion AsQuaternion(BoneRotationEntry bone)
    {
        var r = bone.rotation;
        return new Quaternion(r.x, r.y, r.z, r.w);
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
