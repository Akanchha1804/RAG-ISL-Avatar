// Browser runtime for the ISL avatar (Unity WebGL build).
//
// The browser never runs MediaPipe. The backend has already resolved the gloss
// sequence and chosen one baked clip per gloss (backend/animations/
// anim_gloss_*.json, written by Tools > ISL > Bake Sign Animations). This
// component:
//
//   1. downloads the same VRM the three.js viewport uses (/avatar/model.vrm),
//   2. builds the bone map with SignRig, so names and transforms are the ones
//      the bake used,
//   3. plays the queued clips in order at each clip's own fps, with a short
//      blend at every join,
//   4. reports ready / clip / done / clipMissing / error to the page.
//
// Nothing is invented: a missing clip is skipped and reported by name; a failed
// download is an error, not a placeholder animation.
//
// Coordinate note: the baked JSON stores quaternions in the VRM/glTF frame
// (SignBake.VrmFrame: (x, -y, -z, w)). Unity needs that change applied again,
// which is the same formula because it is a 180 degree rotation about X.
using System;
using System.Collections;
using System.Collections.Generic;
using System.Threading.Tasks;
using UniGLTF;
using UniVRM10;
using UnityEngine;
using UnityEngine.Networking;

[DefaultExecutionOrder(12000)]
public class SignWebPlayer : MonoBehaviour
{
    [Tooltip("Backend origin. Empty = the origin this player is served from (Vite proxies /avatar and /animations).")]
    public string backendOrigin = "";
    [Tooltip("VRM path served by the backend.")]
    public string avatarPath = "/avatar/model.vrm";
    [Tooltip("Idle stance played when a sequence ends.")]
    public string idlePath = "/animations/anim_rest.json";
    [Tooltip("Seconds blended into the first frame of each clip.")]
    public float fadeSeconds = 0.12f;
    [Tooltip("Seconds held between two clips.")]
    public float gapSeconds = 0.08f;

    const int CacheLimit = 24;

    Vrm10Instance _instance;
    SignRig _rig;
    Camera _camera;
    BakedClip _idle;

    readonly Dictionary<string, Transform> _bones = new Dictionary<string, Transform>();
    readonly Dictionary<string, BakedClip> _cache = new Dictionary<string, BakedClip>();
    readonly Dictionary<string, Quaternion> _blendFrom = new Dictionary<string, Quaternion>();
    readonly Queue<string> _pending = new Queue<string>();

    Coroutine _playback;
    bool _ready;

    void Start()
    {
        _camera = Camera.main;
        StartCoroutine(Bootstrap());
    }

    // --- public API called from the page ------------------------------------
    // The host posts {"segments":[{"gloss":"HELLO","url":"/animations/..."}],
    // "loop":false}. The sequence plays once, returns to idle and emits `done`;
    // looping is only used when the host explicitly asks for it. Unknown or
    // missing clips are reported, never faked.
    public void PlayJson(string json)
    {
        if (string.IsNullOrWhiteSpace(json)) return;
        if (!_ready)
        {
            _pending.Enqueue(json);
            return;
        }
        PlaybackRequest request;
        try
        {
            request = JsonUtility.FromJson<PlaybackRequest>(json);
        }
        catch (Exception ex)
        {
            Debug.LogWarning("[SignWebPlayer] bad playback payload: " + ex.Message);
            Emit("error", "bad playback payload");
            return;
        }
        if (request?.segments == null || request.segments.Length == 0)
        {
            Emit("error", "playback payload has no segments");
            return;
        }
        StopPlayback(null);
        _playback = StartCoroutine(PlaySequence(request));
    }

    // SendMessage needs a callable with zero or one argument.
    public void StopPlayback(string unused)
    {
        if (_playback != null)
        {
            StopCoroutine(_playback);
            _playback = null;
        }
        RestoreIdle();
    }

    // --- setup --------------------------------------------------------------
    IEnumerator Bootstrap()
    {
        string avatarUrl = Resolve(avatarPath);
        byte[] bytes = null;
        using (var request = UnityWebRequest.Get(avatarUrl))
        {
            request.downloadHandler = new DownloadHandlerBuffer();
            yield return request.SendWebRequest();
            if (request.result != UnityWebRequest.Result.Success)
            {
                Emit("error", "avatar download failed: " + request.error);
                yield break;
            }
            bytes = request.downloadHandler.data;
        }

        // WebGL has no thread pool, so the default runtime caller - which hands
        // the parse to Task.Run - throws there. RuntimeOnlyNoThreadAwaitCaller
        // keeps every step on the main thread and yields a frame between steps,
        // so the page keeps painting while the model is imported.
        Task<Vrm10Instance> load = null;
        try
        {
            load = Vrm10.LoadBytesAsync(
                bytes,
                canLoadVrm0X: true,
                // The generated VRM 1.0 control rig stays at rest and its
                // Process() copies rest rotations onto the humanoid bones every
                // frame. That discarded every pose ApplyFrame wrote, so the
                // avatar never left the T-pose even though clips were fetched
                // and "clip" events fired. This player drives the humanoid
                // bones directly, so no control rig is generated.
                controlRigGenerationOption: ControlRigGenerationOption.None,
                awaitCaller: new RuntimeOnlyNoThreadAwaitCaller());
        }
        catch (Exception ex)
        {
            ReportLoadFailure(ex);
            yield break;
        }

        while (load != null && !load.IsCompleted) yield return null;

        if (load == null || load.IsFaulted)
        {
            ReportLoadFailure(load != null ? load.Exception : null);
            yield break;
        }
        _instance = load.Result;

        if (_instance == null)
        {
            Emit("error", "VRM load returned no instance");
            yield break;
        }

        // Keep the importer's root orientation; only anchor it at the origin.
        var root = _instance.transform;
        root.SetParent(transform, false);
        root.localPosition = Vector3.zero;

        var animator = _instance.GetComponent<Animator>();
        if (animator != null) animator.enabled = false;

        _rig = new SignRig(_instance);
        if (_rig.Left == null || _rig.Right == null)
        {
            Emit("error", "avatar is missing hand bones");
            yield break;
        }

        BuildBoneMap();
        FrameCamera();

        yield return LoadIdle();

        _ready = true;
        Emit("ready", null);

        while (_pending.Count > 0)
            PlayJson(_pending.Dequeue());
    }

    void ReportLoadFailure(Exception ex)
    {
        Exception inner = ex is AggregateException aggregate && aggregate.InnerException != null
            ? aggregate.InnerException
            : ex;
        string detail = inner != null ? inner.Message : "unknown error";
        Debug.LogError("[SignWebPlayer] VRM load failed: " + (inner ?? ex));
        Emit("error", "VRM load failed: " + detail);
    }

    IEnumerator LoadIdle()
    {
        BakedClip clip = null;
        yield return FetchClip(Resolve(idlePath), c => clip = c);
        _idle = clip;
        if (_idle != null && _idle.frames != null && _idle.frames.Length > 0)
            ApplyFrame(_idle.frames[0], fadeSeconds);
    }

    void FrameCamera()
    {
        if (_camera == null) _camera = Camera.main;
        if (_camera == null || _rig == null) return;

        // Space.forward is the foot->toes direction: the way the avatar looks.
        Vector3 anchor = _rig.Space.origin;
        Vector3 forward = _rig.Space.forward;
        if (forward.sqrMagnitude < 1e-4f) forward = Vector3.forward;
        forward.Normalize();

        _camera.transform.position = anchor + forward * 2.35f + Vector3.up * 0.04f;
        _camera.transform.LookAt(anchor + Vector3.up * 0.02f);
        _camera.fieldOfView = 30f;
        _camera.nearClipPlane = 0.05f;
        _camera.farClipPlane = 20f;
        _camera.clearFlags = CameraClearFlags.SolidColor;
        _camera.backgroundColor = new Color(0.043f, 0.047f, 0.063f, 1f);
    }

    void BuildBoneMap()
    {
        _bones.Clear();
        MapSide("Left", _rig.Left);
        MapSide("Right", _rig.Right);
    }

    void MapSide(string side, HandRig hand)
    {
        if (hand == null) return;
        Map(side + "UpperArm", hand.UpperArm);
        Map(side + "LowerArm", hand.LowerArm);
        Map(side + "Hand", hand.Hand);
        MapChain(side + "Thumb", hand.Thumb);
        MapChain(side + "Index", hand.Index);
        MapChain(side + "Middle", hand.Middle);
        MapChain(side + "Ring", hand.Ring);
        MapChain(side + "Little", hand.Little);
    }

    void Map(string name, Transform bone)
    {
        if (bone != null) _bones[name] = bone;
    }

    void MapChain(string prefix, Transform[] chain)
    {
        if (chain == null) return;
        for (int i = 0; i < chain.Length; i++) Map(prefix + (i + 1), chain[i]);
    }

    // --- playback -----------------------------------------------------------
    IEnumerator PlaySequence(PlaybackRequest request)
    {
        PlaybackSegment[] segments = request.segments;
        int count = segments.Length;
        do
        {
            for (int i = 0; i < count; i++)
            {
                PlaybackSegment segment = segments[i];
                if (segment == null || string.IsNullOrWhiteSpace(segment.url)) continue;

                if (i > 0 && gapSeconds > 0f) yield return new WaitForSeconds(gapSeconds);

                BakedClip clip = null;
                yield return FetchClip(Resolve(segment.url), c => clip = c);
                if (clip == null)
                {
                    Emit("clipMissing", "no baked clip", segment.gloss, i, count);
                    continue;
                }

                Emit("clip", null, segment.gloss, i, count);
                yield return PlayClip(clip);
            }
        } while (request.loop);

        _playback = null;
        RestoreIdle();
        Emit("done", null);
    }

    IEnumerator PlayClip(BakedClip clip)
    {
        BakedFrame[] frames = clip.frames;
        float fps = clip.fps > 0f ? clip.fps : 25f;
        float duration = clip.duration > 0f ? clip.duration : frames.Length / fps;

        CaptureBlendFrom();

        float elapsed = 0f;
        int lastFrame = -1;
        while (elapsed < duration)
        {
            int index = Mathf.Clamp(Mathf.FloorToInt(elapsed * fps), 0, frames.Length - 1);
            if (index != lastFrame)
            {
                ApplyFrame(frames[index], elapsed);
                lastFrame = index;
            }
            yield return null;
            elapsed += Time.deltaTime;
        }

        ApplyFrame(frames[frames.Length - 1], duration);
    }

    void CaptureBlendFrom()
    {
        _blendFrom.Clear();
        foreach (var pair in _bones)
        {
            if (pair.Value != null) _blendFrom[pair.Key] = pair.Value.localRotation;
        }
    }

    void ApplyFrame(BakedFrame frame, float clipTime)
    {
        if (frame?.bones == null) return;

        float blend = fadeSeconds > 0f ? Mathf.Clamp01(clipTime / fadeSeconds) : 1f;
        foreach (BakedBone entry in frame.bones)
        {
            if (entry == null || string.IsNullOrEmpty(entry.name)) continue;
            if (!_bones.TryGetValue(entry.name, out Transform bone) || bone == null) continue;

            BakedRotation r = entry.rotation;
            var target = new Quaternion(r.x, -r.y, -r.z, r.w);
            if (blend < 1f && _blendFrom.TryGetValue(entry.name, out Quaternion from))
                bone.localRotation = Quaternion.Slerp(from, target, blend);
            else
                bone.localRotation = target;
        }
    }

    void RestoreIdle()
    {
        if (_idle != null && _idle.frames != null && _idle.frames.Length > 0)
        {
            CaptureBlendFrom();
            ApplyFrame(_idle.frames[0], fadeSeconds);
        }
        else if (_rig != null)
        {
            _rig.RestoreRest();
        }
    }

    // --- clip loading -------------------------------------------------------
    IEnumerator FetchClip(string url, Action<BakedClip> receive)
    {
        if (string.IsNullOrEmpty(url))
        {
            receive(null);
            yield break;
        }

        if (_cache.TryGetValue(url, out BakedClip cached))
        {
            receive(cached);
            yield break;
        }

        using (var request = UnityWebRequest.Get(url))
        {
            yield return request.SendWebRequest();
            if (request.result != UnityWebRequest.Result.Success)
            {
                Debug.LogWarning("[SignWebPlayer] clip download failed " + url + ": " + request.error);
                receive(null);
                yield break;
            }

            BakedClip clip = null;
            try
            {
                clip = JsonUtility.FromJson<BakedClip>(request.downloadHandler.text);
            }
            catch (Exception ex)
            {
                Debug.LogWarning("[SignWebPlayer] clip parse failed " + url + ": " + ex.Message);
            }

            if (clip?.frames == null || clip.frames.Length == 0)
            {
                receive(null);
                yield break;
            }

            // Bounded cache: clear rather than grow without limit.
            if (_cache.Count >= CacheLimit) _cache.Clear();
            _cache[url] = clip;
            receive(clip);
        }
    }

    // --- helpers ------------------------------------------------------------
    string Resolve(string path)
    {
        if (string.IsNullOrEmpty(path)) return path;
        if (path.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
            path.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            return path;

        string origin = string.IsNullOrEmpty(backendOrigin) ? PageOrigin() : backendOrigin.TrimEnd('/');
        return origin + (path.StartsWith("/") ? path : "/" + path);
    }

    static string PageOrigin()
    {
        string absolute = Application.absoluteURL;
        if (string.IsNullOrEmpty(absolute)) return "";
        try
        {
            return new Uri(absolute).GetLeftPart(UriPartial.Authority);
        }
        catch
        {
            return "";
        }
    }

    void Emit(string type, string message = null, string gloss = null, int index = -1, int count = -1)
    {
        var payload = new StatusMessage
        {
            type = type,
            message = message,
            gloss = gloss,
            index = index,
            count = count,
        };
        SignBridge.Emit(JsonUtility.ToJson(payload));
    }

    // --- JSON shapes --------------------------------------------------------
    [Serializable]
    public class PlaybackRequest
    {
        public PlaybackSegment[] segments;
        public bool loop;
    }

    [Serializable]
    public class PlaybackSegment
    {
        public string gloss;
        public string url;
    }

    [Serializable]
    public class StatusMessage
    {
        public string type;
        public string message;
        public string gloss;
        public int index;
        public int count;
    }

    [Serializable]
    public class BakedClip
    {
        public string sentence;
        public float fps;
        public int frameCount;
        public float duration;
        public bool hasPose;
        public BakedFrame[] frames;
    }

    [Serializable]
    public class BakedFrame
    {
        public int frame;
        public BakedBone[] bones;
    }

    [Serializable]
    public class BakedBone
    {
        public string name;
        public BakedRotation rotation;
    }

    [Serializable]
    public class BakedRotation
    {
        public float x;
        public float y;
        public float z;
        public float w;
    }
}
