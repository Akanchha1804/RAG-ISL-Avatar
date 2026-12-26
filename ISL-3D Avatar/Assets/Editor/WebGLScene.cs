// The scene the browser build ships.
//
// Kept separate from Assets/Avatar.unity (the authoring scene) so a WebGL
// build never depends on editor-only setup, and so rebuilding the browser
// player cannot disturb the scene used for baking.
//
//   Tools > ISL > Create WebGL Scene
//
// Headless callers use Ensure(), which only creates the scene when it is
// missing (BuildWebGL calls it before every build).
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.SceneManagement;

public static class WebGLScene
{
    public const string ScenePath = "Assets/WebGL.unity";

    [MenuItem("Tools/ISL/Create WebGL Scene")]
    public static void Create()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        var cameraGo = new GameObject("Main Camera");
        cameraGo.tag = "MainCamera";
        var camera = cameraGo.AddComponent<Camera>();
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.043f, 0.047f, 0.063f, 1f);
        camera.fieldOfView = 30f;
        cameraGo.transform.position = new Vector3(0f, 1.45f, 2.4f);
        cameraGo.transform.LookAt(new Vector3(0f, 1.3f, 0f));
        cameraGo.AddComponent<AudioListener>();

        var lightGo = new GameObject("Directional Light");
        var light = lightGo.AddComponent<Light>();
        light.type = LightType.Directional;
        light.color = new Color(1f, 0.96f, 0.9f);
        light.intensity = 1.1f;
        lightGo.transform.rotation = Quaternion.Euler(35f, 145f, 0f);

        // SignWebPlayer frames the camera itself once the VRM is loaded, so the
        // transform above is only a sane default for the editor view.
        var playerGo = new GameObject("SignWebPlayer");
        playerGo.AddComponent<SignWebPlayer>();

        EditorSceneManager.MarkSceneDirty(scene);
        bool saved = EditorSceneManager.SaveScene(scene, ScenePath);
        AssetDatabase.Refresh();

        if (saved) Debug.Log("[WebGLScene] created " + ScenePath);
        else Debug.LogError("[WebGLScene] could not save " + ScenePath);
    }

    // A serialized WebGL-only profile keeps the post-process shader variants
    // available in the player. No depth of field, motion blur or vignette:
    // the signer must remain sharp and unobscured.
    const string StudioProfilePath = "Assets/Settings/ISLStudioFinish.asset";

    static VolumeProfile StudioProfile()
    {
        var profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>(StudioProfilePath);
        if (profile == null)
        {
            profile = ScriptableObject.CreateInstance<VolumeProfile>();
            AssetDatabase.CreateAsset(profile, StudioProfilePath);
        }

        if (!profile.TryGet<Bloom>(out var bloom))
        {
            bloom = profile.Add<Bloom>(false);
            AssetDatabase.AddObjectToAsset(bloom, profile);
        }
        bloom.threshold.Override(1.05f);
        bloom.intensity.Override(0.14f);
        bloom.scatter.Override(0.48f);
        bloom.clamp.Override(2.5f);
        bloom.highQualityFiltering.Override(false);
        bloom.downscale.Override(BloomDownscaleMode.Quarter);
        bloom.maxIterations.Override(3);
        bloom.filter.Override(BloomFilterMode.Dual);
        EditorUtility.SetDirty(bloom);

        if (!profile.TryGet<ColorAdjustments>(out var grade))
        {
            grade = profile.Add<ColorAdjustments>(false);
            AssetDatabase.AddObjectToAsset(grade, profile);
        }
        grade.postExposure.Override(0.28f);
        grade.contrast.Override(1f);
        grade.saturation.Override(12f);
        grade.hueShift.Override(0f);
        grade.colorFilter.Override(new Color(1f, 0.995f, 0.975f));
        EditorUtility.SetDirty(grade);

        EditorUtility.SetDirty(profile);
        AssetDatabase.SaveAssets();
        return profile;
    }

    static void EnsureStudioFinish(Scene scene)
    {
        // The named camera and volume belong to WebGL.unity only.
        Camera camera = null;
        Volume volume = null;
        foreach (var root in scene.GetRootGameObjects())
        {
            if (root.name == "Main Camera") camera = root.GetComponent<Camera>();
            if (root.name == "ISL Studio Finish") volume = root.GetComponent<Volume>();
        }
        if (camera == null) throw new InvalidDataException("WebGL main camera missing");
        var data = camera.GetUniversalAdditionalCameraData();
        data.renderPostProcessing = true;
        data.volumeLayerMask = 1;
        camera.allowHDR = true;
        if (volume == null)
        {
            var go = new GameObject("ISL Studio Finish");
            SceneManager.MoveGameObjectToScene(go, scene);
            volume = go.AddComponent<Volume>();
        }
        volume.isGlobal = true;
        volume.priority = 1f;
        volume.sharedProfile = StudioProfile();
        EditorSceneManager.MarkSceneDirty(scene);
        if (!EditorSceneManager.SaveScene(scene))
            throw new IOException("Could not save WebGL studio finish");
    }

    public static void Ensure()
    {
        if (!File.Exists(ScenePath)) Create();
        var scene = SceneManager.GetSceneByPath(ScenePath);
        bool opened = !scene.isLoaded;
        if (opened) scene = EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Additive);
        try { EnsureStudioFinish(scene); }
        finally { if (opened) EditorSceneManager.CloseScene(scene, true); }
    }
}
