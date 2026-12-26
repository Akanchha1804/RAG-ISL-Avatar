// Renders every frame of a clip to PNG with a temporary camera, so the result
// can be looked at (or put in a report) without fighting the editor layout.
//
// Tools > ISL > Render Sign Frames   writes one PNG per frame to a temp folder.
// It can also be started from a flag file, which is how the automation runs it.
//
// The camera is created with HideAndDontSave and destroyed afterwards, and every
// bone is restored, so the scene is left exactly as it was found.
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;
using UniVRM10;

public static class SignRender
{
    const string RequestFlag = @"C:\Users\user\AppData\Local\Temp\opencode\sign-render.request";
    const string OutFolder = @"C:\Users\user\AppData\Local\Temp\opencode\signframes";
    const int Width = 420;
    const int Height = 640;

    [MenuItem("Tools/ISL/Render Sign Frames")]
    public static void RenderNow()
    {
        Run("help_me_landmarks.json", OutFolder);
    }

    // Batch QA for the reviewed alphabet. ISL_RENDER_LETTERS selects the
    // letters (default: the ones with the largest measured wrist angle).
    [MenuItem("Tools/ISL/Render Alphabet QA")]
    public static void RenderAlphabetQa()
    {
        var letters = Environment.GetEnvironmentVariable("ISL_RENDER_LETTERS") ?? "UOBKT";
        foreach (var letter in letters)
        {
            if (letter < 'A' || letter > 'Z') continue;
            Run("fingerspell_" + char.ToLowerInvariant(letter) + ".json",
                Path.Combine(OutFolder, "letter_" + letter));
        }
    }

    // Headless render of any clips, for comparing a bake against its source
    // footage. ISL_RENDER_CLIP accepts one or more clip names (comma
    // separated) or full paths: landmark files are retargeted and rendered,
    // and baked animations (anim_*.json from backend/animations) are rendered
    // from their stored bone rotations, the way the browser plays them.
    // ISL_RENDER_OUT overrides the output folder and is only used when a
    // single clip is named.
    //   Unity -batchmode -quit -executeMethod SignRender.RenderCli
    public static void RenderCli()
    {
        string clips = Environment.GetEnvironmentVariable("ISL_RENDER_CLIP");
        if (string.IsNullOrWhiteSpace(clips)) clips = "help_me_landmarks.json";
        string folderOverride = Environment.GetEnvironmentVariable("ISL_RENDER_OUT");
        var names = clips.Split(',', StringSplitOptions.RemoveEmptyEntries);
        foreach (var raw in names)
        {
            string clip = raw.Trim();
            if (clip.Length == 0) continue;
            string folder = names.Length == 1 && !string.IsNullOrWhiteSpace(folderOverride)
                ? folderOverride
                : Path.Combine(string.IsNullOrWhiteSpace(folderOverride) ? OutFolder : folderOverride, Path.GetFileNameWithoutExtension(clip));
            Run(clip, folder);
        }
        if (Application.isBatchMode) EditorApplication.Exit(0);
    }

    [InitializeOnLoadMethod]
    static void AutoRun()
    {
        RequestFile.Register(RequestFlag, () => Run("help_me_landmarks.json", OutFolder));
    }

    static void Run(string clipName, string folder)
    {
        Vrm10Instance createdInstance = null;
        GameObject qaKey = null, qaFill = null, qaBounce = null;
        var previousAmbientMode = RenderSettings.ambientMode;
        var previousAmbientLight = RenderSettings.ambientLight;
        try
        {
            var instance = UnityEngine.Object.FindFirstObjectByType<Vrm10Instance>();
            if (!instance)
            {
                // Batchmode opens no scene. Load the same VRM the bake uses and
                // destroy it again below, so the project is not modified.
                var modelOverride = Environment.GetEnvironmentVariable("ISL_RENDER_MODEL"); var modelPath = string.IsNullOrWhiteSpace(modelOverride) ? "Assets/model_isl.vrm" : modelOverride; var vrmAsset = AssetDatabase.LoadAssetAtPath<GameObject>(modelPath);
                if (vrmAsset)
                {
                    var go = GameObject.Instantiate(vrmAsset);
                    go.name = "ISL Avatar (render)";
                    instance = go.GetComponent<Vrm10Instance>();
                    if (!instance) instance = go.GetComponentInChildren<Vrm10Instance>();
                    createdInstance = instance;
                }
            }
            if (!instance) { Debug.LogError("[SignRender] no Vrm10Instance"); return; }

            var rig = new SignRig(instance);
            var wristCorrectives = new WristPoseCorrectives(instance.transform, rig);
            if (rig.Left == null || rig.Right == null) { Debug.LogError("[SignRender] hands missing"); return; }

            if (Environment.GetEnvironmentVariable("ISL_RENDER_PBR_LIGHTING") == "1")
            {
                var space = rig.Space;
                qaKey = new GameObject("PBR QA key") { hideFlags = HideFlags.HideAndDontSave };
                var key = qaKey.AddComponent<Light>();
                key.type = LightType.Directional;
                key.color = new Color(1f, 0.96f, 0.92f);
                key.intensity = 1.05f;
                qaKey.transform.rotation = Quaternion.LookRotation((-space.forward * 0.82f - space.right * 0.75f - Vector3.up * 0.95f).normalized);
                qaFill = new GameObject("PBR QA fill") { hideFlags = HideFlags.HideAndDontSave };
                var fill = qaFill.AddComponent<Light>();
                fill.type = LightType.Directional;
                fill.color = new Color(0.88f, 0.93f, 1f);
                fill.intensity = 0.24f;
                qaFill.transform.rotation = Quaternion.LookRotation((-space.forward * 0.6f + space.right * 0.9f - Vector3.up * 0.35f).normalized);
                RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
                RenderSettings.ambientLight = new Color(0.27f, 0.27f, 0.27f);
                if (Environment.GetEnvironmentVariable("ISL_RENDER_SOFT_SKIN_LIGHTING") == "1")
                {
                    // Fill the underside and opposing faces of acute bends;
                    // avoid the hard grey elbows produced by key-only lighting.
                    key.intensity = 0.70f;
                    fill.intensity = 0.48f;
                    qaFill.transform.rotation = Quaternion.LookRotation((-space.forward * 0.80f + space.right * 0.80f + Vector3.up * 0.30f).normalized);
                    qaBounce = new GameObject("Soft skin bounce") { hideFlags = HideFlags.HideAndDontSave };
                    var bounce = qaBounce.AddComponent<Light>();
                    bounce.type = LightType.Directional;
                    bounce.color = new Color(1f,0.96f,0.92f);
                    bounce.intensity = 0.30f;
                    qaBounce.transform.rotation = Quaternion.LookRotation((-space.forward * 0.55f - space.right * 0.35f + Vector3.up * 0.80f).normalized);
                    RenderSettings.ambientLight = new Color(0.42f,0.42f,0.42f);
                }
                foreach (var renderer in instance.GetComponentsInChildren<SkinnedMeshRenderer>(true))
                    foreach (var material in renderer.sharedMaterials)
                        if (material != null && material.name.IndexOf("Body", StringComparison.OrdinalIgnoreCase) >= 0 &&
                            material.name.IndexOf("SKIN", StringComparison.OrdinalIgnoreCase) >= 0)
                    Debug.Log("[PBR QA] body material " + material.name + ", shader " + material.shader.name);
            }
            // Baked clips (backend/animations/anim_*.json) hold the bone rotations
            // the browser plays, so they are rendered as stored. That checks the
            // clip that actually ships instead of a fresh retarget of its source.
            var bakedPath = ResolveBaked(clipName);
            if (bakedPath != null)
            {
                var baked = JsonUtility.FromJson<SignWebPlayer.BakedClip>(File.ReadAllText(bakedPath));
                if (baked?.frames == null || baked.frames.Length == 0)
                {
                    Debug.LogError("[SignRender] no frames in baked clip: " + bakedPath);
                    return;
                }
                var map = BakedBoneMap(rig);
                Debug.Log("[SignRender] baked " + bakedPath + " (" + baked.frames.Length + " frames)");
                ShowClip(instance, rig, baked.frames.Length, folder, i => { ApplyBaked(baked.frames[i], map); wristCorrectives.Apply(); });
                return;
            }

            string error;
            var clip = SignClip.Load(clipName, out error);
            if (clip == null) { Debug.LogError("[SignRender] " + error); return; }

            rig.Calibrate(clip);
            ShowClip(instance, rig, clip.frames.Length, folder, i => { rig.ApplyFrame(i, clip); wristCorrectives.Apply(); });
        }
        catch (Exception ex)
        {
            Debug.LogError("[SignRender] " + ex);
        }
        finally
        {
            if (qaKey) UnityEngine.Object.DestroyImmediate(qaKey);
            if (qaFill) UnityEngine.Object.DestroyImmediate(qaFill);
            if (qaBounce) UnityEngine.Object.DestroyImmediate(qaBounce);
            RenderSettings.ambientMode = previousAmbientMode;
            RenderSettings.ambientLight = previousAmbientLight;
            if (createdInstance)
                UnityEngine.Object.DestroyImmediate(createdInstance.gameObject);
        }
    }

    static Vector3 ReviewViewDirection(Vector3 forward)
    {
        var raw = Environment.GetEnvironmentVariable("ISL_RENDER_YAW");
        if (!float.TryParse(raw, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out float yaw)) yaw = 0f;
        return Quaternion.AngleAxis(Mathf.Clamp(yaw, -80f, 80f), Vector3.up) * forward;
    }

    static void ShowClip(Vrm10Instance instance, SignRig rig, int frameCount, string folder,
                         Action<int> apply)
    {
        Directory.CreateDirectory(folder);
        foreach (var f in Directory.GetFiles(folder, "*.png")) File.Delete(f);

        // The Animator keeps its clip pose on the model and re-applies it
        // when the camera renders in edit mode, which is why an earlier
        // version of this tool produced 20 identical images. Turning it off
        // for the duration leaves only the retargeted pose.
        var animator = instance.GetComponent<Animator>();
        var animatorWasEnabled = animator != null && animator.enabled;
        if (animator != null) animator.enabled = false;

        // Skinned meshes in edit mode are only re-skinned when the renderer
        // decides it is visible, and that decision is made from bounds that are
        // themselves computed from the previous skinning pass. Capturing from a
        // camera that is not the scene view therefore tends to freeze the mesh
        // at whatever pose it had when the tool started: bones move (they can be
        // logged) while every rendered frame shows the same body. Forcing
        // updateWhenOffscreen for the capture makes the skinning run every render.
        var skinned = instance.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        var offscreenBefore = new bool[skinned.Length];
        var originals = new Mesh[skinned.Length];
        var baked = new Mesh[skinned.Length];
        var twinFilter = new MeshFilter[skinned.Length];
        var twinRender = new MeshRenderer[skinned.Length];
        for (var i = 0; i < skinned.Length; i++)
        {
            offscreenBefore[i] = skinned[i].updateWhenOffscreen;
            skinned[i].updateWhenOffscreen = true;
            originals[i] = skinned[i].sharedMesh;
            baked[i] = new Mesh { hideFlags = HideFlags.HideAndDontSave };

            // Assigning the baked mesh back to the SkinnedMeshRenderer does
            // not work: the renderer keeps its bone array and skins the
            // already-posed mesh a second time, so every captured frame came
            // out byte-identical. A plain MeshRenderer has no skinning, so it
            // draws exactly the geometry that was baked.
            var go = new GameObject("bake_" + i) { hideFlags = HideFlags.HideAndDontSave };
            go.transform.SetParent(skinned[i].transform, false);
            twinFilter[i] = go.AddComponent<MeshFilter>();
            twinRender[i] = go.AddComponent<MeshRenderer>();
            twinRender[i].sharedMaterials = skinned[i].sharedMaterials;
            twinRender[i].shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            twinRender[i].receiveShadows = false;
            go.SetActive(false);
        }

        // Frame the avatar from the front, using the rig's own idea of which
        // way it is facing rather than assuming world axes.
        var space = rig.Space;
        var focus = space.origin + Vector3.up * (0.02f);
        var camGo = new GameObject("SignRenderCamera") { hideFlags = HideFlags.HideAndDontSave };
        var cam = camGo.AddComponent<Camera>();
        cam.hideFlags = HideFlags.HideAndDontSave;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = new Color(0.09f, 0.10f, 0.12f);
        cam.fieldOfView = 34f;
        cam.nearClipPlane = 0.05f;
        cam.farClipPlane = 30f;
        cam.enabled = false;
        cam.transform.position = focus + ReviewViewDirection(space.forward) * 2.30f + Vector3.up * 0.03f;
        cam.transform.LookAt(focus);

        var rt = new RenderTexture(Width, Height, 24, RenderTextureFormat.ARGB32);
        rt.Create();
        var tex = new Texture2D(Width, Height, TextureFormat.RGB24, false);
        cam.targetTexture = rt;

        // Batch mode's first camera render can run before the avatar's
        // materials finish compiling/texture setup, which tinted frame 0 green
        // in the QA captures. Warm the renderer on frame 0 and throw the
        // result away so every written frame uses the compiled materials.
        if (frameCount > 0)
        {
            apply(0);
            BakeInto(skinned, baked, originals, twinFilter, twinRender);
            cam.Render();
            ShowSkinned(skinned, twinRender);
        }

        var written = new List<string>();
        for (var i = 0; i < frameCount; i++)
        {
            apply(i);
            BakeInto(skinned, baked, originals, twinFilter, twinRender);
            cam.Render();
            ShowSkinned(skinned, twinRender);

            var previous = RenderTexture.active;
            RenderTexture.active = rt;
            tex.ReadPixels(new Rect(0, 0, Width, Height), 0, 0);
            tex.Apply();
            RenderTexture.active = previous;

            var path = Path.Combine(folder, "f" + i.ToString("D2") + ".png");
            File.WriteAllBytes(path, tex.EncodeToPNG());
            written.Add(path);

            Debug.Log("[SignRender] frame " + i
                      + "  L " + Mm(rig.Left.Hand.position) + "  R " + Mm(rig.Right.Hand.position));
        }

        for (var i = 0; i < skinned.Length; i++) skinned[i].updateWhenOffscreen = offscreenBefore[i];

        cam.targetTexture = null;
        rt.Release();
        UnityEngine.Object.DestroyImmediate(rt);
        UnityEngine.Object.DestroyImmediate(tex);
        UnityEngine.Object.DestroyImmediate(camGo);

        rig.RestoreRest();
        if (animator != null) animator.enabled = animatorWasEnabled;
        SceneView.RepaintAll();
        EditorApplication.QueuePlayerLoopUpdate();

        Debug.Log("[SignRender] wrote " + written.Count + " frames to " + folder);

        if (animator != null) animator.enabled = false;
        RenderHands(rig, frameCount, apply, Path.Combine(folder, "hands"), skinned, baked, originals,
                    twinFilter, twinRender);
        if (animator != null) animator.enabled = animatorWasEnabled;

        for (var i = 0; i < skinned.Length; i++)
        {
            if (skinned[i] && originals[i] != null) skinned[i].sharedMesh = originals[i];
            if (baked[i]) UnityEngine.Object.DestroyImmediate(baked[i]);
            if (twinRender[i]) UnityEngine.Object.DestroyImmediate(twinRender[i].gameObject);
        }
        rig.RestoreRest();
        PrefabHygiene.StripBoneRotations(instance.gameObject);
        SceneView.RepaintAll();
        EditorApplication.QueuePlayerLoopUpdate();
    }

    // Baked clip for a name or path: backend/animations/anim_*.json, or a direct
    // path to a JSON whose frames store bones instead of landmarks.
    static string ResolveBaked(string fileOrPath)
    {
        if (string.IsNullOrEmpty(fileOrPath)) return null;
        if (File.Exists(fileOrPath))
            return IsBaked(fileOrPath) ? fileOrPath : null;
        var name = Path.GetFileName(fileOrPath);
        if (!name.EndsWith(".json", StringComparison.OrdinalIgnoreCase)) name += ".json";
        var root = Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));
        var inAnimations = Path.Combine(root, "backend", "animations", name);
        return File.Exists(inAnimations) ? inAnimations : null;
    }

    static bool IsBaked(string path)
    {
        var text = File.ReadAllText(path);
        return text.Contains("\"frameCount\"") && text.Contains("\"bones\"");
    }

    // Same bone names and frame convention as SignWebPlayer, which is what the
    // browser runs. The bake stores VRM-frame quaternions (x, -y, -z, w), so
    // applying them straight back to the Unity bones uses the same formula.
    static Dictionary<string, Transform> BakedBoneMap(SignRig rig)
    {
        var map = new Dictionary<string, Transform>();
        MapSide(map, "Left", rig.Left);
        MapSide(map, "Right", rig.Right);
        return map;
    }

    static void MapSide(Dictionary<string, Transform> map, string side, HandRig hand)
    {
        if (hand == null) return;
        Map(map, side + "UpperArm", hand.UpperArm);
        Map(map, side + "LowerArm", hand.LowerArm);
        Map(map, side + "Hand", hand.Hand);
        MapChain(map, side + "Thumb", hand.Thumb);
        MapChain(map, side + "Index", hand.Index);
        MapChain(map, side + "Middle", hand.Middle);
        MapChain(map, side + "Ring", hand.Ring);
        MapChain(map, side + "Little", hand.Little);
    }

    static void Map(Dictionary<string, Transform> map, string name, Transform bone)
    {
        if (bone != null) map[name] = bone;
    }

    static void MapChain(Dictionary<string, Transform> map, string prefix, Transform[] chain)
    {
        if (chain == null) return;
        for (var i = 0; i < chain.Length; i++) Map(map, prefix + (i + 1), chain[i]);
    }

    static void ApplyBaked(SignWebPlayer.BakedFrame frame, Dictionary<string, Transform> bones)
    {
        if (frame?.bones == null) return;
        foreach (var entry in frame.bones)
        {
            if (entry == null || string.IsNullOrEmpty(entry.name)) continue;
            if (!bones.TryGetValue(entry.name, out var bone) || bone == null) continue;
            var r = entry.rotation;
            bone.localRotation = new Quaternion(r.x, -r.y, -r.z, r.w);
        }
    }

    // Edit mode does not re-skin inside a synchronous loop. Camera.Render() draws
    // with whatever skinning the last editor tick produced, so every captured
    // frame came out with the same body even though the bones - and the
    // renderers' own bounds - tracked the pose. Baking the current pose into a
    // static mesh makes the captured geometry exactly the pose just applied.
    static void BakeInto(SkinnedMeshRenderer[] skinned, Mesh[] baked, Mesh[] originals,
                         MeshFilter[] filters, MeshRenderer[] twins)
    {
        for (var i = 0; i < skinned.Length; i++)
        {
            var s = skinned[i];
            if (!s || !s.enabled || originals[i] == null) continue;
            s.sharedMesh = originals[i];
            s.BakeMesh(baked[i], true);
            filters[i].sharedMesh = baked[i];
            s.enabled = false;
            twins[i].gameObject.SetActive(true);
        }
    }

    // The scene has to be left as it was found, so the skinned renderers come
    // back on and the capture twins switch off after every render.
    static void ShowSkinned(SkinnedMeshRenderer[] skinned, MeshRenderer[] twins)
    {
        for (var i = 0; i < skinned.Length; i++)
        {
            if (!skinned[i]) continue;
            skinned[i].enabled = true;
            if (twins[i]) twins[i].gameObject.SetActive(false);
        }
    }

    // Close-ups of each hand, so the handshape can actually be seen. The camera
    // sits 0.55 m in front of the hand along the avatar's facing direction.
    static void RenderHands(SignRig rig, int frameCount, Action<int> apply, string folder,
                                     SkinnedMeshRenderer[] skinned, Mesh[] baked, Mesh[] originals,
                                     MeshFilter[] filters, MeshRenderer[] twins)
    {
        Directory.CreateDirectory(folder);
        foreach (var f in Directory.GetFiles(folder, "*.png")) File.Delete(f);

        var space = rig.Space;
        var camGo = new GameObject("SignHandCamera") { hideFlags = HideFlags.HideAndDontSave };
        var cam = camGo.AddComponent<Camera>();
        cam.hideFlags = HideFlags.HideAndDontSave;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = new Color(0.09f, 0.10f, 0.12f);
        cam.fieldOfView = 26f;
        cam.nearClipPlane = 0.02f;
        cam.farClipPlane = 10f;
        cam.enabled = false;

        var rt = new RenderTexture(HandSize, HandSize, 24, RenderTextureFormat.ARGB32);
        rt.Create();
        var tex = new Texture2D(HandSize, HandSize, TextureFormat.RGB24, false);
        cam.targetTexture = rt;

        var written = 0;
        for (var i = 0; i < frameCount; i++)
        {
            apply(i);
            BakeInto(skinned, baked, originals, filters, twins);
            foreach (var isLeft in new[] { true, false })
            {
                var handRig = isLeft ? rig.Left : rig.Right;
                if (handRig == null) continue;
                var focus = handRig.Hand.position + (handRig.Middle[0].position - handRig.Hand.position) * 0.5f;
                cam.transform.position = focus + ReviewViewDirection(space.forward) * 0.55f + Vector3.up * 0.01f;
                cam.transform.LookAt(focus);
                cam.Render();

                var previous = RenderTexture.active;
                RenderTexture.active = rt;
                tex.ReadPixels(new Rect(0, 0, HandSize, HandSize), 0, 0);
                tex.Apply();
                RenderTexture.active = previous;

                File.WriteAllBytes(Path.Combine(folder, (isLeft ? "L" : "R") + i.ToString("D2") + ".png"), tex.EncodeToPNG());
                written++;
            }
            ShowSkinned(skinned, twins);
        }

        cam.targetTexture = null;
        rt.Release();
        UnityEngine.Object.DestroyImmediate(rt);
        UnityEngine.Object.DestroyImmediate(tex);
        UnityEngine.Object.DestroyImmediate(camGo);

        Debug.Log("[SignRender] wrote " + written + " hand close-ups to " + folder);
    }

    const int HandSize = 300;

    static string Mm(Vector3 v)
    {
        return "(" + (v.x * 1000f).ToString("0") + ", " + (v.y * 1000f).ToString("0") + ", " + (v.z * 1000f).ToString("0") + ")";
    }
}
#if false
// reload 210043
#endif
#if false
// reload 210319
#endif
