// Forwards a message from the Unity player to the page that hosts it.
//
// The player runs inside an iframe on /unity/index.html (see
// Assets/WebGLTemplates/ISL/index.html). That page defines __islUnityEvent,
// which re-posts the message to window.parent so the React app can react to
// "ready", per-clip and "done" events. Nothing here decides what to animate;
// it only carries status strings.
mergeInto(LibraryManager.library, {
  ISL_Emit: function (messagePtr) {
    var message = UTF8ToString(messagePtr);
    if (typeof window !== 'undefined' && typeof window.__islUnityEvent === 'function') {
      window.__islUnityEvent(message);
    }
  },
});
