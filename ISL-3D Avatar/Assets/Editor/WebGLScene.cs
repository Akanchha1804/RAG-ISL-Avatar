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

    public static void Ensure()
    {
        if (!File.Exists(ScenePath)) Create();
    }
}
