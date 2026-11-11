// Plays one recorded landmark clip on the avatar in the Scene view, without
// pressing Play and without the backend or the web UI.
//
// Tools > ISL > Play Sign   opens the window and starts looping the clip.
// Tools > ISL > Stop Sign Preview   restores the rest pose and closes it.
//
// Read-only with respect to the project: every bone this window touches is put
// back when it closes, and nothing is saved.
using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using UniVRM10;
using System.Linq;

public class SignPreview : EditorWindow
{
    const string DefaultClip = "help_me_landmarks.json";

    SignClipData clip;
    SignRig rig;
    PrefabHygiene hygiene;
    GameObject avatar;
    string clipName = DefaultClip;
    string status = "";
    int frame;
    bool playing = true;
    bool loop = true;
    double accumulator;
    double lastTick;
    Vector2 scroll;

    [MenuItem("Tools/ISL/Play Sign")]
    public static void Open()
    {
        var window = GetWindow<SignPreview>("Play Sign");
        window.minSize = new Vector2(360, 330);
        var screenW = Screen.currentResolution.width / EditorGUIUtility.pixelsPerPoint;
        var screenH = Screen.currentResolution.height / EditorGUIUtility.pixelsPerPoint;
        window.position = new Rect(20f, 110f, 380f, Mathf.Min(520f, screenH - 150f));
        window.Show();
    }

    [MenuItem("Tools/ISL/Stop Sign Preview")]
    public static void Stop()
    {
        if (HasOpenInstances<SignPreview>()) GetWindow<SignPreview>().Close();
    }

    // Lets the preview be started from a file, which avoids driving Unity's menu
    // with synthetic clicks.
    const string RequestFlag = @"C:\Users\user\AppData\Local\Temp\opencode\sign-preview.request";

    [InitializeOnLoadMethod]
    static void AutoOpen()
    {
        RequestFile.Register(RequestFlag, Open);
        RequestFile.Register(FrameFlag, SetFrameFromFile);
    }

    // Steps the preview to a fixed frame and pauses, so a still can be captured
    // for a specific moment of the clip instead of whenever the loop happens to
    // be. The file holds the frame number.
    const string FrameFlag = @"C:\Users\user\AppData\Local\Temp\opencode\sign-frame.request";

    static void SetFrameFromFile(string payload)
    {
        // FindFirstObjectByType only sees scene objects, so it never returns an
        // EditorWindow. HasOpenInstances/GetWindow are the APIs that do.
        if (!HasOpenInstances<SignPreview>())
        {
            Debug.LogWarning("[SignPreview] frame request ignored: preview is not open");
            return;
        }
        var window = GetWindow<SignPreview>();
        if (!window || window.clip == null || window.rig == null)
        {
            Debug.LogWarning("[SignPreview] frame request ignored: preview is not ready");
            return;
        }
        // "play" restarts the loop; a number holds that frame. Motion has to be
        // observable, not just single stills, and clicking the window's own Play
        // button cannot be done from a script.
        if (string.Equals(payload.Trim(), "play", StringComparison.OrdinalIgnoreCase))
        {
            window.frame = 0;
            window.playing = true;
            window.Apply();
            window.Repaint();
            Debug.Log("[SignPreview] playing from frame 0");
            return;
        }

        int wanted;
        if (!int.TryParse(payload.Trim(), out wanted))
        {
            Debug.LogWarning("[SignPreview] frame request ignored: bad payload '" + payload + "'");
            return;
        }
        window.frame = Mathf.Clamp(wanted, 0, window.clip.frames.Length - 1);
        window.playing = false;
        window.Apply();
        window.Repaint();
        SceneView.RepaintAll();
        Debug.Log("[SignPreview] holding frame " + window.frame + " of " + window.clip.frames.Length);
    }

    void OnEnable()
    {
        lastTick = EditorApplication.timeSinceStartup;
        EditorApplication.update += Tick;
        EditorSceneManager.sceneSaving += OnSceneSaving;
        EditorSceneManager.sceneSaved += OnSceneSaved;
        Reload();
    }

    void OnDisable()
    {
        EditorApplication.update -= Tick;
        EditorSceneManager.sceneSaving -= OnSceneSaving;
        EditorSceneManager.sceneSaved -= OnSceneSaved;
        ClearPose();
        SceneView.RepaintAll();
        EditorApplication.QueuePlayerLoopUpdate();
    }

    // A saved scene must never carry the preview pose. Unity moves a bone and
    // records a prefab override immediately, so the override list is dirty for as
    // long as this window is open and playing - anyone pressing Ctrl+S, or any
    // tool that saves, would bake the current frame into the scene. Putting the
    // rest pose back and restoring the filtered override list inside the save
    // callback makes the file clean no matter who saves. The pose is re-applied on
    // sceneSaved, so the preview keeps playing.
    void OnSceneSaving(Scene scene, string path)
    {
        if (avatar == null || scene != avatar.scene) return;
        ClearPose();
    }

    void OnSceneSaved(Scene scene)
    {
        if (avatar == null || scene != avatar.scene) return;
        hygiene = PrefabHygiene.Begin(avatar);
        if (playing && rig != null) Apply();
    }

    void ClearPose()
    {
        if (rig != null) rig.RestoreRest();
        if (hygiene != null) { hygiene.End(); hygiene = null; }
    }

    void Reload()
    {
        ClearPose();

        var instance = FindObjectsByType<Vrm10Instance>(FindObjectsSortMode.None).FirstOrDefault();
        if (!instance)
        {
            status = "No Vrm10Instance in the open scene.";
            rig = null;
            return;
        }

        avatar = instance.gameObject;

        // Snapshot the prefab override list before touching a single bone, so
        // previewing cannot leave the scene dirty with pose overrides.
        hygiene = PrefabHygiene.Begin(avatar);

        string error;
        clip = SignClip.Load(clipName, out error);
        if (clip == null)
        {
            status = error;
            rig = null;
            return;
        }

        rig = new SignRig(instance);
        rig.Calibrate(clip);

        if (rig.Left == null || rig.Right == null)
        {
            status = "Avatar is missing hand bones: " + (rig.Left == null ? "left " : "") + (rig.Right == null ? "right" : "");
            rig = null;
            return;
        }

        frame = 0;
        accumulator = 0;
        status = instance.name + "  " + Path.GetFileName(error ?? clipName)
               + "  " + clip.frames.Length + " frames @ " + rig.Fps.ToString("0") + " fps"
               + "  scale " + (rig.Space.metresPerPixel * 1000f).ToString("0.0") + " mm/px";
    }

    void Tick()
    {
        if (rig == null || clip == null) return;

        var now = EditorApplication.timeSinceStartup;
        var dt = now - lastTick;
        lastTick = now;

        if (playing)
        {
            accumulator += dt;
            var step = 1.0 / Mathf.Max(1f, rig.Fps);
            while (accumulator >= step)
            {
                accumulator -= step;
                frame++;
                if (frame >= clip.frames.Length)
                {
                    if (loop) frame = 0;
                    else { frame = clip.frames.Length - 1; playing = false; }
                }
            }
            Apply();
            Repaint();
        }
    }

    void Apply()
    {
        if (rig == null || clip == null) return;
        rig.Apply(clip.frames[Mathf.Clamp(frame, 0, clip.frames.Length - 1)], clip);
        SceneView.RepaintAll();
        EditorApplication.QueuePlayerLoopUpdate();
    }

    void OnGUI()
    {
        if (rig == null)
        {
            EditorGUILayout.HelpBox(status, MessageType.Warning);
            clipName = EditorGUILayout.TextField("Clip", clipName);
            if (GUILayout.Button("Load")) Reload();
            return;
        }

        EditorGUILayout.LabelField(clip.video_name, EditorStyles.boldLabel);
        EditorGUILayout.LabelField(status, EditorStyles.miniLabel);
        EditorGUILayout.Space();

        using (new EditorGUILayout.HorizontalScope())
        {
            if (GUILayout.Button(playing ? "Pause" : "Play")) playing = !playing;
            if (GUILayout.Button("< Frame")) { frame = Mathf.Max(0, frame - 1); playing = false; Apply(); }
            if (GUILayout.Button("Frame >")) { frame = Mathf.Min(clip.frames.Length - 1, frame + 1); playing = false; Apply(); }
            if (GUILayout.Button("Restart")) { frame = 0; playing = true; Apply(); }
        }

        var newFrame = EditorGUILayout.IntSlider("Frame", frame, 0, clip.frames.Length - 1);
        if (newFrame != frame) { frame = newFrame; playing = false; Apply(); }

        loop = EditorGUILayout.Toggle("Loop", loop);

        var poseFrame = clip.frames[Mathf.Clamp(frame, 0, clip.frames.Length - 1)];
        var hands = poseFrame.hands;
        var left = hands != null && hands.Any(h => SignRig.ResolveSide(h, poseFrame.pose) == "Left");
        var right = hands != null && hands.Any(h => SignRig.ResolveSide(h, poseFrame.pose) == "Right");
        EditorGUILayout.LabelField(
            "hands this frame: " + (left ? "left " : "") + (right ? "right" : "") +
            (left || right ? "" : "none (held)"), EditorStyles.miniLabel);

        EditorGUILayout.Space();
        using (new EditorGUILayout.HorizontalScope())
        {
            if (GUILayout.Button("Rest pose")) { rig.RestoreRest(); Apply(); }
            if (GUILayout.Button("Recapture rest")) { rig.RestoreRest(); rig.RecaptureRest(); }
            if (GUILayout.Button("Reload clip")) Reload();
        }

        EditorGUILayout.Space();
        EditorGUILayout.HelpBox(
            "Hand shape comes from the recording. " +
            (clip.has_pose
                ? "The arm is posed from the recorded shoulder, elbow and wrist, so the " +
                  "elbow bend and hand height are the signer's own."
                : "This clip holds hands only, so the arm is placed by IK and the hand " +
                  "height is a guess.\n\nDepth is taken from MediaPipe z, the weakest " +
                  "channel in the file.") +
            "\n\nClosing this window restores the rest pose. Nothing is saved.",
            MessageType.Info);
    }
}
#if false
// reload 213235
#endif
