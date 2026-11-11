// Lets the editor tools be started from outside Unity by creating a file.
//
// The obvious design - check for the file once in [InitializeOnLoadMethod] -
// only works if the file happens to exist at the exact moment the domain
// reloads, so a request written a second later was silently ignored. Polling
// from EditorApplication.update instead means a request is picked up within
// half a second whenever it is written, with no reload needed.
//
// The file's contents are read before it is deleted and handed to the handler,
// because a handler that re-reads the path itself finds nothing: the poll has
// already removed the file. That was a real bug - the frame-stepping request
// read its own path and threw, so every capture was of an arbitrary frame.
//
// This is development scaffolding: the request files belong to the automation
// workflow, and the tools they start are also available from the ISL menu.
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;

public static class RequestFile
{
    class Entry
    {
        public string Path;
        public Action<string> Run;
        public double NextCheck;
    }

    static readonly List<Entry> entries = new List<Entry>();
    static bool hooked;

    public static void Register(string path, Action run)
    {
        Register(path, _ => run());
    }

    public static void Register(string path, Action<string> run)
    {
        entries.Add(new Entry { Path = path, Run = run });
        if (hooked) return;
        hooked = true;
        EditorApplication.update += Poll;
    }

    static void Poll()
    {
        var now = EditorApplication.timeSinceStartup;
        foreach (var entry in entries)
        {
            if (now < entry.NextCheck) continue;
            entry.NextCheck = now + 0.5;
            if (!File.Exists(entry.Path)) continue;

            // Read first, delete second: the handler may need the payload, and
            // the file must not fire twice.
            string payload = string.Empty;
            try { payload = File.ReadAllText(entry.Path); } catch (Exception) { }
            File.Delete(entry.Path);

            try
            {
                entry.Run(payload);
            }
            catch (Exception ex)
            {
                Debug.LogError("[RequestFile] " + entry.Path + " failed: " + ex);
            }
        }
    }
}
