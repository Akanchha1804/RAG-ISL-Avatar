// Play-mode counterpart to Tools > ISL > Play Sign: same retargeting, driven by
// the normal update loop so it can be recorded or shown on a build.
//
// The Animator has to go: it writes the humanoid pose every frame from its clip,
// and VRM applies that pose too. Direct bone writes lose unless we either stop
// the Animator or run after it, so this does both (order 11500 > VRM's 11000).
using UnityEngine;
using UniVRM10;

[DefaultExecutionOrder(11500)]
public class SignPlayer : MonoBehaviour
{
    [Tooltip("Clip file name in ISL_MediaPipe/output_landmarks, or an absolute path.")]
    public string clip = "help_me_landmarks.json";
    public bool loop = true;
    public float speed = 1f;
    [Tooltip("Stop the Animator so its pose clip cannot overwrite ours.")]
    public bool stopAnimator = true;

    SignClipData data;
    SignRig rig;
    float elapsed;
    int frame = -1;

    void Awake()
    {
        var instance = GetComponent<Vrm10Instance>();
        if (!instance) instance = FindFirstObjectByType<Vrm10Instance>();
        if (!instance) { Debug.LogError("[SignPlayer] no Vrm10Instance found"); enabled = false; return; }

        string error;
        data = SignClip.Load(clip, out error);
        if (data == null) { Debug.LogError("[SignPlayer] " + error); enabled = false; return; }

        rig = new SignRig(instance);
        rig.Calibrate(data);
        if (rig.Left == null || rig.Right == null)
        {
            Debug.LogError("[SignPlayer] hand bones missing");
            enabled = false;
            return;
        }

        if (stopAnimator)
        {
            var animator = instance.GetComponent<Animator>();
            if (animator) animator.enabled = false;
        }

        Debug.Log("[SignPlayer] " + error + ", scale " + (rig.Space.metresPerPixel * 1000f).ToString("0.0") + " mm/px");
    }

    void LateUpdate()
    {
        if (rig == null || data == null) return;

        elapsed += Time.deltaTime * Mathf.Max(0.01f, speed);
        var next = Mathf.FloorToInt(elapsed * rig.Fps);
        if (next >= data.frames.Length)
        {
            if (loop) { next %= data.frames.Length; elapsed = next / rig.Fps; }
            else next = data.frames.Length - 1;
        }
        if (next == frame) return;
        frame = next;

        rig.Apply(data.frames[frame], data);
    }

    void OnDisable()
    {
        if (rig != null) rig.RestoreRest();
    }

    [ContextMenu("Restart")]
    public void Restart()
    {
        elapsed = 0f;
        frame = -1;
    }
}
