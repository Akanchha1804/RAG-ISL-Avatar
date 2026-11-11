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

    [InitializeOnLoadMethod]
    static void AutoRun()
    {
        RequestFile.Register(RequestFlag, () => Run("help_me_landmarks.json", OutFolder));
    }

    static void Run(string clipName, string folder)
    {
        try
        {
            var instance = UnityEngine.Object.FindFirstObjectByType<Vrm10Instance>();
            if (!instance) { Debug.LogError("[SignRender] no Vrm10Instance"); return; }

            string error;
            var clip = SignClip.Load(clipName, out error);
            if (clip == null) { Debug.LogError("[SignRender] " + error); return; }

            var rig = new SignRig(instance);
            rig.Calibrate(clip);
            if (rig.Left == null || rig.Right == null) { Debug.LogError("[SignRender] hands missing"); return; }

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
            cam.transform.position = focus + space.forward * 2.30f + Vector3.up * 0.03f;
            cam.transform.LookAt(focus);

            var rt = new RenderTexture(Width, Height, 24, RenderTextureFormat.ARGB32);
            rt.Create();
            var tex = new Texture2D(Width, Height, TextureFormat.RGB24, false);
            cam.targetTexture = rt;

            var written = new List<string>();
            for (var i = 0; i < clip.frames.Length; i++)
            {
                rig.Apply(clip.frames[i], clip);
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
            RenderHands(rig, clip, Path.Combine(folder, "hands"), skinned, baked, originals,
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
        catch (Exception ex)
        {
            Debug.LogError("[SignRender] " + ex);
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
    static void RenderHands(SignRig rig, SignClipData clip, string folder,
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
        for (var i = 0; i < clip.frames.Length; i++)
        {
            rig.Apply(clip.frames[i], clip);
            BakeInto(skinned, baked, originals, filters, twins);
            foreach (var isLeft in new[] { true, false })
            {
                var handRig = isLeft ? rig.Left : rig.Right;
                if (handRig == null) continue;
                var focus = handRig.Hand.position + (handRig.Middle[0].position - handRig.Hand.position) * 0.5f;
                cam.transform.position = focus + space.forward * 0.55f + Vector3.up * 0.01f;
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
