// One-way status channel from the Unity player to the hosting page.
//
// In a WebGL build the call goes through Assets/Plugins/WebGL/SignBridge.jslib
// and ends up on window.__islUnityEvent. In the editor and in a desktop build
// there is no page, so the message is logged instead of dropped silently.
using System.Runtime.InteropServices;
using UnityEngine;

public static class SignBridge
{
#if UNITY_WEBGL && !UNITY_EDITOR
    [DllImport("__Internal")]
    static extern void ISL_Emit(string message);
#endif

    public static void Emit(string message)
    {
#if UNITY_WEBGL && !UNITY_EDITOR
        ISL_Emit(message);
#else
        Debug.Log("[SignBridge] " + message);
#endif
    }
}
