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
    WristPoseCorrectives _wristCorrectives;
    Camera _camera;
    float _viewYaw = -4f;
    float _playbackRate = 1f;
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
        // Allow only this known local mesh variant. The standard avatar
        // endpoint remains the default for all other clients and builds.
        var path = avatarPath;
        bool pbrVariant = false;
        bool softArmVariant = false;
        if (Uri.TryCreate(Application.absoluteURL, UriKind.Absolute, out var pageUrl))
        {
            if (pageUrl.Query == "?mesh=smoothed")
                path = "/unity/mesh-variants/model_isl_smoothed.vrm";
            else if (pageUrl.Query == "?mesh=pbr")
            {
                path = "/unity/mesh-variants/model_isl_pbr_skin.vrm";
                pbrVariant = true;
            }
            else if (pageUrl.Query == "?mesh=palm-pose")
            {
                path = "/unity/mesh-variants/model_isl_palm_pose_candidate.vrm";
                pbrVariant = true;
                softArmVariant = true;
            }
            else if (pageUrl.Query == "?mesh=wrist-adaptive")
            {
                path = "/unity/mesh-variants/model_isl_wrist_adaptive.vrm";
                pbrVariant = true;
                softArmVariant = true;
            }
            else if (pageUrl.Query == "?mesh=arm-soft")
            {
                path = "/unity/mesh-variants/model_isl_arm_soft.vrm";
                pbrVariant = true;
                softArmVariant = true;
            }
        }
        string avatarUrl = Resolve(path);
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
        _wristCorrectives = new WristPoseCorrectives(_instance.transform, _rig);
        if (pbrVariant) ApplyPbrSkinLighting(softArmVariant);
        else ApplyReadableSkinLighting();
        FrameCamera();
        if (softArmVariant) ApplyStudioGlow();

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

    // Camera angle and playback rate affect presentation only: neither
    // changes the avatar's baked rotations or sign sequence.
    public void SetViewYaw(string value)
    {
        if (!float.TryParse(value, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var degrees) ||
            float.IsNaN(degrees) || float.IsInfinity(degrees)) return;
        _viewYaw = Mathf.Clamp(degrees, -70f, 70f);
        FrameCamera();
    }

    public void SetPlaybackRate(string value)
    {
        if (!float.TryParse(value, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out var rate) ||
            float.IsNaN(rate) || float.IsInfinity(rate)) return;
        _playbackRate = Mathf.Clamp(rate, 0f, 1.5f);
    }

    void ApplyPbrSkinLighting(bool softenArms = false)
    {
        var space = _rig.Space;
        var keyObject = GameObject.Find("Directional Light");
        var key = keyObject != null ? keyObject.GetComponent<Light>() : null;
        if (key != null)
        {
            key.color = new Color(1f, 0.96f, 0.92f);
            key.intensity = 1.05f;
            key.transform.rotation = Quaternion.LookRotation((-space.forward * 0.82f - space.right * 0.75f - Vector3.up * 0.95f).normalized);
        }
        var fillObject = new GameObject("PBR fill");
        var fill = fillObject.AddComponent<Light>();
        fill.type = LightType.Directional;
        fill.color = new Color(0.88f, 0.93f, 1f);
        fill.intensity = 0.24f;
        fill.transform.rotation = Quaternion.LookRotation((-space.forward * 0.6f + space.right * 0.9f - Vector3.up * 0.35f).normalized);
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.27f, 0.27f, 0.27f);
        if (softenArms)
        {
            // Balanced key, fill and bounce preserve the PBR shading without
            // the severe grey patches on the underside of wrists and elbows.
            if (key != null)
            {
                key.intensity = 0.70f;
                // A single low-strength filtered key shadow adds contact depth
                // to hands, forearms and clothing. Fill and bounce remain
                // unshadowed so hand shapes are readable from every view.
                key.shadows = LightShadows.Soft;
                key.shadowStrength = 0.34f;
                RenderSettings.sun = key;
            }
            fill.intensity = 0.48f;
            fill.transform.rotation = Quaternion.LookRotation((-space.forward * 0.80f + space.right * 0.80f + Vector3.up * 0.30f).normalized);
            var bounceObject = new GameObject("Soft skin bounce");
            var bounce = bounceObject.AddComponent<Light>();
            bounce.type = LightType.Directional;
            bounce.color = new Color(1f,0.96f,0.92f);
            bounce.intensity = 0.30f;
            bounce.transform.rotation = Quaternion.LookRotation((-space.forward * 0.55f - space.right * 0.35f + Vector3.up * 0.80f).normalized);
            RenderSettings.ambientLight = new Color(0.42f,0.42f,0.42f);
        }
    }

    // A single self-lit backdrop pass and a low-energy rim light give the
    // signing space a studio glow without bloom or skin emission.
    // Neither changes the mesh, bones, baked clips or hand materials.
    void ApplyStudioGlow()
    {
        if (_camera == null || _rig == null) return;
        var shader = Shader.Find("ISL/StudioGlow");
        if (shader != null && shader.isSupported)
        {
            var backdrop = GameObject.CreatePrimitive(PrimitiveType.Quad);
            backdrop.name = "Emissive studio backdrop";
            backdrop.transform.SetParent(_camera.transform, false);
            backdrop.transform.localPosition = new Vector3(0f, 0f, 5f);
            backdrop.transform.localScale = new Vector3(20f, 20f, 1f);
            var collider = backdrop.GetComponent<Collider>();
            if (collider != null) Destroy(collider);
            var mesh = backdrop.GetComponent<MeshRenderer>();
            mesh.sharedMaterial = new Material(shader);
            mesh.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            mesh.receiveShadows = false;
            mesh.lightProbeUsage = UnityEngine.Rendering.LightProbeUsage.Off;
            mesh.reflectionProbeUsage = UnityEngine.Rendering.ReflectionProbeUsage.Off;
        }

        var space = _rig.Space;
        var rimObject = new GameObject("Soft studio rim");
        var rim = rimObject.AddComponent<Light>();
        rim.type = LightType.Directional;
        rim.color = new Color(0.78f, 0.94f, 1f);
        rim.intensity = 0.18f;
        rim.shadows = LightShadows.None;
        rim.transform.rotation = Quaternion.LookRotation((space.forward * 0.9f + space.right * 0.35f - Vector3.up * 0.6f).normalized);
    }

    void ApplyReadableSkinLighting()
    {
        if (_instance == null) return;
        // The avatar's original MToon body skin has nearly binary shading,
        // high GI equalization, and a bright matcap. These flattened the
        // fingers into a pale silhouette. Adjust the downloaded instance's
        // body material only; keep the VRM file and face styling intact.
        foreach (var renderer in _instance.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        foreach (var material in renderer.sharedMaterials)
        {
            if (material == null || material.name.IndexOf("Body", StringComparison.OrdinalIgnoreCase) < 0 ||
                material.name.IndexOf("SKIN", StringComparison.OrdinalIgnoreCase) < 0) continue;
            if (material.HasProperty("_ShadingToonyFactor")) material.SetFloat("_ShadingToonyFactor", 0.48f);
            if (material.HasProperty("_GiEqualization")) material.SetFloat("_GiEqualization", 0.45f);
            if (material.HasProperty("_MatcapColor"))
            {
                var color = material.GetColor("_MatcapColor");
                material.SetColor("_MatcapColor", new Color(color.r * 0.3f, color.g * 0.3f, color.b * 0.3f, color.a));
            }
        }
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

        var view = Quaternion.AngleAxis(_viewYaw, Vector3.up) * forward;
        _camera.transform.position = anchor + view * 2.35f + Vector3.up * 0.07f;
        _camera.transform.LookAt(anchor + Vector3.up * 0.02f);
        _camera.fieldOfView = 32f;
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

        yield return EaseToIdle();
        _playback = null;
        Emit("done", null);
    }

    IEnumerator PlayClip(BakedClip clip)
    {
        BakedFrame[] frames = clip.frames;
        float fps = clip.fps > 0f ? clip.fps : 25f;
        float duration = clip.duration > 0f ? clip.duration : frames.Length / fps;

        CaptureBlendFrom();

        float elapsed = 0f;
        while (elapsed < duration)
        {
            // Preserve every baked keyframe at its recorded timestamp, but
            // interpolate on the display clock rather than hold 25-fps poses.
            // This removes visible finger/arm stepping at higher refresh rates.
            float position = Mathf.Clamp(elapsed * fps, 0f, frames.Length - 1);
            int index = Mathf.FloorToInt(position);
            int next = Mathf.Min(index + 1, frames.Length - 1);
            ApplyInterpolatedFrame(frames[index], frames[next], position - index, elapsed);
            yield return null;
            elapsed += Time.unscaledDeltaTime * _playbackRate;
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
        ApplyInterpolatedFrame(frame, null, 0f, clipTime);
    }

    static Quaternion UnityRotation(BakedBone entry)
    {
        var r = entry.rotation;
        return new Quaternion(r.x, -r.y, -r.z, r.w);
    }

    void ApplyInterpolatedFrame(BakedFrame frame, BakedFrame next, float fraction, float clipTime)
    {
        if (frame?.bones == null) return;
        float blend = fadeSeconds > 0f ? Mathf.Clamp01(clipTime / fadeSeconds) : 1f;
        for (var i = 0; i < frame.bones.Length; i++)
        {
            var entry = frame.bones[i];
            if (entry == null || string.IsNullOrEmpty(entry.name)) continue;
            if (!_bones.TryGetValue(entry.name, out Transform bone) || bone == null) continue;
            var target = UnityRotation(entry);
            if (fraction > 0f && next?.bones != null)
            {
                // Unity's baker emits a stable bone order. Check it nonetheless
                // so an incomplete imported/legacy frame never blends wrong joints.
                BakedBone following = i < next.bones.Length ? next.bones[i] : null;
                if (following == null || following.name != entry.name)
                {
                    following = null;
                    foreach (var candidate in next.bones)
                        if (candidate != null && candidate.name == entry.name) { following = candidate; break; }
                }
                if (following != null) target = Quaternion.Slerp(target, UnityRotation(following), fraction);
            }
            if (blend < 1f && _blendFrom.TryGetValue(entry.name, out Quaternion from))
                bone.localRotation = Quaternion.Slerp(from, target, blend);
            else
                bone.localRotation = target;
        }
        _wristCorrectives?.Apply();
    }

    IEnumerator EaseToIdle()
    {
        if (_idle?.frames == null || _idle.frames.Length == 0 || fadeSeconds <= 0f)
        {
            RestoreIdle();
            yield break;
        }
        CaptureBlendFrom();
        float elapsed = 0f;
        while (elapsed < fadeSeconds)
        {
            ApplyFrame(_idle.frames[0], elapsed);
            yield return null;
            elapsed += Time.unscaledDeltaTime * _playbackRate;
        }
        ApplyFrame(_idle.frames[0], fadeSeconds);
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
            _wristCorrectives?.Apply();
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

