// Puts the Play-mode driver on the avatar in the open scene, and cleans up the
// prefab overrides that sign previewing leaves on the bones.
//
// Tools > ISL > Attach Player to Avatar   adds SignPlayer, strips bone-rotation
//                                         overrides and saves the scene.
//
// Kept as a menu item rather than done by hand-editing the scene YAML, so the
// component is serialised by Unity itself and the change is visible in the diff.
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UniVRM10;

public static class SignSetup
{
    const string RequestFlag = @"C:\Users\user\AppData\Local\Temp\opencode\sign-attach.request";

    [MenuItem("Tools/ISL/Attach Player to Avatar")]
    public static void Attach()
    {
        var instance = Object.FindFirstObjectByType<Vrm10Instance>();
        if (!instance)
        {
            Debug.LogError("[SignSetup] no Vrm10Instance in the open scene");
            return;
        }

        var go = instance.gameObject;
        var player = go.GetComponent<SignPlayer>();
        if (player == null) player = go.AddComponent<SignPlayer>();
        player.clip = "help_me_landmarks.json";
        player.loop = true;
        player.speed = 1f;
        player.stopAnimator = true;

        // Must happen after any posing has been reverted: an override list that
        // still holds bone rotations would be written straight back on save.
        var stripped = PrefabHygiene.StripBoneRotations(go);

        EditorUtility.SetDirty(player);
        EditorUtility.SetDirty(go);
        var scene = go.scene;
        EditorSceneManager.MarkSceneDirty(scene);
        EditorSceneManager.SaveScene(scene);

        Debug.Log("[SignSetup] SignPlayer on " + go.name + "; stripped " + stripped
                  + " bone-rotation overrides; saved " + scene.name);
    }

    [InitializeOnLoadMethod]
    static void AutoAttach()
    {
        if (!System.IO.File.Exists(RequestFlag)) return;
        System.IO.File.Delete(RequestFlag);
        EditorApplication.delayCall += Attach;
    }
}
