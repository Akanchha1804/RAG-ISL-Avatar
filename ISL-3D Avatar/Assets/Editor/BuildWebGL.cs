// Builds the avatar scene as a WebGL player for the browser demo.
//
// Tools > ISL > Build WebGL Player
//   -> frontend/public/unity/  (index.html + Build/ + TemplateData/)
//
// Headless:
//   Unity -batchmode -quit -projectPath "ISL-3D Avatar" \
//     -executeMethod BuildWebGL.BuildCli -logFile -
//
// Uses Assets/WebGL.unity (created on demand by WebGLScene) and the project's
// ISL template, which exposes window.__islPlay and forwards player status to
// the hosting page. Override the output with ISL_WEBGL_OUT.
//
// Without the WebGL Build Support module BuildPipeline reports the target as
// unavailable and this exits non-zero instead of writing a partial folder.
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;
using UnityEngine.Rendering;

public static class BuildWebGL
{
    const string DefaultOut = "../frontend/public/unity";
    const string Template = "PROJECT:ISL";

    // Shaders the runtime VRM importer looks up with Shader.Find after the
    // build. Nothing in the scene uses them, so without this list the build
    // strips them and Vrm10.LoadBytesAsync fails at "new Material(shader)" with
    // "Value cannot be null. Parameter name: Shader" (seen in the first WebGL
    // smoke test). Always-included shaders survive stripping with all variants.
    static readonly string[] RuntimeShaders =
    {
        "VRM10/Universal Render Pipeline/MToon10",
        "VRM10/MToon10",
        "UniGLTF/UniUnlit",
        "Universal Render Pipeline/Lit",
        "Hidden/UniGLTF/StandardMapImporter",
        "ISL/StudioGlow",
    };

    [MenuItem("Tools/ISL/Build WebGL Player")]
    public static void BuildMenu() => Build(DefaultOut);

    public static void BuildCli()
    {
        string outDir = Environment.GetEnvironmentVariable("ISL_WEBGL_OUT");
        Build(string.IsNullOrWhiteSpace(outDir) ? DefaultOut : outDir);
    }

    static void Build(string relativeOut)
    {
        WebGLScene.Ensure();

        if (!File.Exists(WebGLScene.ScenePath))
        {
            Fail("scene missing: " + WebGLScene.ScenePath);
            return;
        }

        // The custom template only exists in Assets/WebGLTemplates/ISL. Falling
        // back to the stock template would produce a page with no bridge, so a
        // missing template is a hard failure.
        if (!Directory.Exists("Assets/WebGLTemplates/ISL"))
        {
            Fail("template missing: Assets/WebGLTemplates/ISL");
            return;
        }
        PlayerSettings.WebGL.template = Template;
        PlayerSettings.WebGL.decompressionFallback = true;

        EnsureRuntimeShaders();

        string projectRoot = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
        string outDir = Path.GetFullPath(Path.Combine(projectRoot, relativeOut));
        Directory.CreateDirectory(outDir);

        var options = new BuildPlayerOptions
        {
            scenes = new[] { WebGLScene.ScenePath },
            locationPathName = outDir,
            target = BuildTarget.WebGL,
            options = BuildOptions.None,
        };

        BuildReport report = BuildPipeline.BuildPlayer(options);
        BuildSummary summary = report.summary;
        if (summary.result != BuildResult.Succeeded)
        {
            Fail(
                $"WebGL build failed: {summary.result}, errors={summary.totalErrors}. " +
                "Install 'WebGL Build Support' in Unity Hub if the target is unavailable.");
            return;
        }

        Debug.Log($"[BuildWebGL] ok -> {outDir} ({summary.totalSize} bytes)");
        if (Application.isBatchMode) EditorApplication.Exit(0);
    }

    static void Fail(string message)
    {
        Debug.LogError("[BuildWebGL] " + message);
        if (Application.isBatchMode) EditorApplication.Exit(1);
    }

    // Idempotently adds RuntimeShaders to ProjectSettings/GraphicsSettings.asset.
    // The change is saved, so a build from a fresh checkout carries the same
    // list and does not depend on someone remembering to tick a box in the UI.
    static void EnsureRuntimeShaders()
    {
        var settings = GraphicsSettings.GetGraphicsSettings();
        if (settings == null)
        {
            Debug.LogWarning("[BuildWebGL] GraphicsSettings unavailable; VRM shaders may be stripped");
            return;
        }

        var serialized = new SerializedObject(settings);
        SerializedProperty list = serialized.FindProperty("m_AlwaysIncludedShaders");
        if (list == null)
        {
            Debug.LogWarning("[BuildWebGL] m_AlwaysIncludedShaders not found; VRM shaders may be stripped");
            return;
        }

        var present = new HashSet<UnityEngine.Object>();
        for (int i = 0; i < list.arraySize; i++)
            present.Add(list.GetArrayElementAtIndex(i).objectReferenceValue);

        bool changed = false;
        foreach (string name in RuntimeShaders)
        {
            Shader shader = Shader.Find(name);
            if (shader == null)
            {
                Debug.LogWarning("[BuildWebGL] shader not found in project: " + name);
                continue;
            }
            if (!present.Add(shader)) continue;

            int index = list.arraySize;
            list.InsertArrayElementAtIndex(index);
            list.GetArrayElementAtIndex(index).objectReferenceValue = shader;
            changed = true;
            Debug.Log("[BuildWebGL] always-included shader added: " + name);
        }

        if (!changed) return;
        serialized.ApplyModifiedProperties();
        AssetDatabase.SaveAssets();
        Debug.Log("[BuildWebGL] GraphicsSettings updated with " + RuntimeShaders.Length + " runtime shaders");
    }
}
