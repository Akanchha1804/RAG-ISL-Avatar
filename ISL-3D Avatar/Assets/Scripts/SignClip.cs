// Data model for the landmark clips produced by ISL_MediaPipe/batch_process.py.
//
// One file is one recorded sentence: a list of frames at a fixed fps, each frame
// holding zero, one or two hands of 21 MediaPipe landmarks in normalised image
// coordinates (x, y in 0..1 of the frame, z relative to the wrist, also in
// image-width units).
using System;
using System.IO;
using UnityEngine;

[Serializable]
public class LandmarkPoint
{
    public float x;
    public float y;
    public float z;
    // Only pose landmarks carry these; hand landmarks leave them at 0.
    public float visibility;
    public float presence;
}

[Serializable]
public class HandFrame
{
    public int hand_index;
    public LandmarkPoint[] landmarks;
    // Metric 3D for the same 21 joints, in metres, origin at the hand's own
    // centre. Present on clips extracted after hand-world support; older clips
    // leave it null and the retarget falls back to the image landmarks.
    public LandmarkPoint[] world;
    public string handedness;
    public float handedness_score;
    // Set only on frames the baker synthesised to bridge a detector dropout
    // (SignRetarget.FillHandGaps). Those frames are an interpolation, so the
    // body pose in the same frame can no longer be trusted to say which arm the
    // hand belongs to; the side it was interpolated for is exact and wins.
    [System.NonSerialized] public string sideHint;
}

// Body pose for one frame. "landmarks" are normalised image coordinates, the
// same units as the hand landmarks; "world" is metres with the origin between
// the hips, which is what makes real arm lengths and real depth available.
[Serializable]
public class PoseFrameData
{
    public LandmarkPoint[] landmarks;
    public LandmarkPoint[] world;
}

[Serializable]
public class PoseFrame
{
    public int frame_index;
    public float timestamp_ms;
    public HandFrame[] hands;
    public PoseFrameData pose;
}

// Reviewed animation metadata is opt-in and separate from raw landmarks.
// Each four-frame phase is [start, full-strength, hold-through, end].
[Serializable]
public class ReviewedPalmContact
{
    public int[] phase;
    public bool aligned_digits;
}

[Serializable]
public class ReviewedPalmKey
{
    public int frame;
    public float up, forward, across;
}

[Serializable]
public class ReviewedSupportGesture
{
    public int[] contact, open, fist, chest_guide, settle, right_open;
    public ReviewedPalmKey[] right_open_keys;
    public int[] smooth_left, smooth_right, chest_mix;
    public bool chest_before, support_thumb_tucked;
}


[Serializable]
public class ReviewedDirectionalGesture
{
    public int[] phase;
    public bool left;
    public string target;
    public float forward, up, medial;
}

[Serializable]
public class ReviewedPinchGesture
{
    public int[] phase;
    public bool left;
    public bool span_clip;
    public int[] close_extended;
}

[Serializable]
public class ReviewedFingertipTarget
{
    public int[] phase;
    public bool left;
    public string target;
    public float up, forward, lateral;
    public float forearm_roll, gather_scale, thumb_base_scale;
}

[Serializable]
public class ReviewedFingerExtension
{
    public int[] phase;
    public bool left;
}
[Serializable]
public class ReviewedThumbsUpGesture
{
    public int[] phase;
    public bool left, right;
    public float medial, forward, up;
}

[Serializable]
public class SignClipData
{
    public string video_name;
    public float fps;
    public int frame_count;
    public int width;
    public int height;
    public int processed_frames;
    public int pose_frames;
    public bool has_pose;
    public PoseFrame[] frames;
    public int cleaned_frame_count;
    public ReviewedSupportGesture[] reviewed_support_gestures;
    public ReviewedPalmContact[] reviewed_palm_contacts;
    public ReviewedDirectionalGesture[] reviewed_directional_gestures;
    public ReviewedThumbsUpGesture[] reviewed_thumbs_up;
    public ReviewedFingerExtension[] reviewed_finger_extensions;
    public ReviewedPinchGesture[] reviewed_pinch_gestures;
    public ReviewedFingertipTarget[] reviewed_fingertip_targets;
}

public static class SignClip
{
    // Newest data wins: a clip re-extracted with body pose is preferred, and a
    // clip that has not been re-extracted yet still loads from the old folder.
    public static readonly string[] FoldersRelativeToProject =
    {
        // Review overrides are explicitly curated animation sources, separate from raw data.
        "ISL_MediaPipe/output_landmarks_pose_reviewed",
        "ISL_MediaPipe/output_landmarks_pose",
        "ISL_MediaPipe/output_landmarks_pose_fingerspell",
        "ISL_MediaPipe/output_landmarks",
    };

    public static string Resolve(string fileOrPath)
    {
        if (string.IsNullOrEmpty(fileOrPath)) fileOrPath = "help_me_landmarks.json";
        if (File.Exists(fileOrPath)) return Path.GetFullPath(fileOrPath);
        if (!fileOrPath.EndsWith(".json", StringComparison.OrdinalIgnoreCase)) fileOrPath += "_landmarks.json";

        // Assets/ -> project root -> ISL_MediaPipe/output_landmarks[_pose]
        var root = Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));
        foreach (var folder in FoldersRelativeToProject)
        {
            var candidate = Path.Combine(root, folder.Replace('/', Path.DirectorySeparatorChar), fileOrPath);
            if (File.Exists(candidate)) return candidate;
        }
        return null;
    }

    // Returns null on failure and puts the reason in message. On success message
    // describes what was loaded - callers display it as a status line, so it is
    // not an error channel.
    public static SignClipData Load(string fileOrPath, out string message)
    {
        message = null;
        var path = Resolve(fileOrPath);
        if (path == null)
        {
            message = "clip not found: " + fileOrPath;
            return null;
        }
        try
        {
            var json = File.ReadAllText(path);
            var data = JsonUtility.FromJson<SignClipData>(json);
            if (data == null || data.frames == null || data.frames.Length == 0)
            {
                message = "clip parsed but holds no frames: " + path;
                return null;
            }
            message = path + "  (" + data.frames.Length + " frames @ " + data.fps + " fps, "
                + data.width + "x" + data.height + (data.has_pose ? ", body pose" : ", hands only") + ")";
            return data;
        }
        catch (Exception ex)
        {
            message = "clip failed to parse: " + ex.Message;
            return null;
        }
    }

    // MediaPipe landmarks into a single isotropic unit: pixels. Normalising x by
    // the width and y by the height would squash a 240x320 portrait clip.
    public static Vector3 ToPixels(LandmarkPoint p, float width, float height)
    {
        return new Vector3(p.x * width, p.y * height, p.z * width);
    }

    public static HandFrame Hand(PoseFrame frame, string handedness)
    {
        if (frame == null || frame.hands == null) return null;
        foreach (var h in frame.hands)
        {
            if (h != null && string.Equals(h.handedness, handedness, StringComparison.OrdinalIgnoreCase)) return h;
        }
        return null;
    }
}
