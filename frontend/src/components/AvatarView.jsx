// Three.js VRM avatar player for baked Unity animations.
//
// Loads the project's VRM model from /avatar/model.vrm and plays per-frame
// bone rotations baked by Tools > ISL > Bake Sign Animations. Two playback
// shapes come from the backend:
//
//   animation_url   one clip covering a reviewer-approved sentence
//   animation_clips baked per-gloss clips in signing order (novel sentences)
//
// The clips are played in sequence with a short blend at the joins, so a
// composed sentence signs gloss by gloss instead of freezing.
//
// Honest scoping: only corpus sentences (102) and glosses (184) have baked
// animation. Novel sentences are experimental gloss-by-gloss playback, not
// fluent ISL, and glosses with no bake are reported in the result text
// rather than faked on the avatar.
import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { disposeModel, loadAvatarModel } from './avatarModelLoader';

// Blended window at a clip join. Long enough to hide the pose step between
// two gloss clips, short enough not to blur the first handshape.
const CLIP_FADE_SECONDS = 0.12;
const TMP_QUAT = new THREE.Quaternion();
// Cache at most this many clip JSONs (gloss clips are ~0.2-0.6 MB each).
const CLIP_CACHE_LIMIT = 60;

// Unity HumanBodyBones name -> VRM bone names (from VRMC_vrm humanoid mapping).
// The baked JSON uses Unity humanoid names (LeftUpperArm, LeftHand, etc.);
// the VRM file uses J_Bip_* names. This table maps exactly.
const BONE_ALIASES = {
  // Arms
  LeftUpperArm:   ['J_Bip_L_UpperArm'],
  LeftLowerArm:   ['J_Bip_L_LowerArm'],
  LeftHand:       ['J_Bip_L_Hand'],
  RightUpperArm:  ['J_Bip_R_UpperArm'],
  RightLowerArm:  ['J_Bip_R_LowerArm'],
  RightHand:      ['J_Bip_R_Hand'],
  // Left fingers (VRM: Thumb1=Metacarpal, Thumb2=Proximal, Thumb3=Distal)
  LeftThumb1:     ['J_Bip_L_Thumb1'],
  LeftThumb2:     ['J_Bip_L_Thumb2'],
  LeftThumb3:     ['J_Bip_L_Thumb3'],
  LeftIndex1:     ['J_Bip_L_Index1'],
  LeftIndex2:     ['J_Bip_L_Index2'],
  LeftIndex3:     ['J_Bip_L_Index3'],
  LeftMiddle1:    ['J_Bip_L_Middle1'],
  LeftMiddle2:    ['J_Bip_L_Middle2'],
  LeftMiddle3:    ['J_Bip_L_Middle3'],
  LeftRing1:      ['J_Bip_L_Ring1'],
  LeftRing2:      ['J_Bip_L_Ring2'],
  LeftRing3:      ['J_Bip_L_Ring3'],
  LeftLittle1:    ['J_Bip_L_Little1'],
  LeftLittle2:    ['J_Bip_L_Little2'],
  LeftLittle3:    ['J_Bip_L_Little3'],
  // Right fingers
  RightThumb1:    ['J_Bip_R_Thumb1'],
  RightThumb2:    ['J_Bip_R_Thumb2'],
  RightThumb3:    ['J_Bip_R_Thumb3'],
  RightIndex1:    ['J_Bip_R_Index1'],
  RightIndex2:    ['J_Bip_R_Index2'],
  RightIndex3:    ['J_Bip_R_Index3'],
  RightMiddle1:   ['J_Bip_R_Middle1'],
  RightMiddle2:   ['J_Bip_R_Middle2'],
  RightMiddle3:   ['J_Bip_R_Middle3'],
  RightRing1:     ['J_Bip_R_Ring1'],
  RightRing2:     ['J_Bip_R_Ring2'],
  RightRing3:     ['J_Bip_R_Ring3'],
  RightLittle1:   ['J_Bip_R_Little1'],
  RightLittle2:   ['J_Bip_R_Little2'],
  RightLittle3:   ['J_Bip_R_Little3'],
};

// Unity humanoid bone name -> the VRM bone in the loaded model.
function findBone(boneMap, unityName) {
  // 1) Exact match.
  if (boneMap.has(unityName)) return boneMap.get(unityName);

  // 2) Alias list.
  const aliases = BONE_ALIASES[unityName];
  if (aliases) {
    for (const alias of aliases) {
      if (boneMap.has(alias)) return boneMap.get(alias);
    }
  }

  // 3) Case-insensitive contains match (last resort).
  const lower = unityName.toLowerCase();
  for (const [name, bone] of boneMap) {
    if (name.toLowerCase().includes(lower)) return bone;
  }
  return null;
}

// Apply one frame of a baked clip to the model's bones.
function applyFrame(frame, boneMap, model) {
  if (!frame) return;
  frame.bones.forEach((entry) => {
    const bone = findBone(boneMap, entry.name);
    if (bone) {
      bone.quaternion.set(
        entry.rotation.x,
        entry.rotation.y,
        entry.rotation.z,
        entry.rotation.w
      );
    }
  });
  if (model) model.updateMatrixWorld();
}

export default function AvatarView({ animationUrl, animationClips, hasResult = false }) {
  const containerRef = useRef(null);
  const [error, setError] = useState(null);
  const [modelLoaded, setModelLoaded] = useState(false);

  // three.js objects (kept in refs so they survive re-renders)
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const modelRef = useRef(null);
  const boneMapRef = useRef(new Map());
  const clipsRef = useRef([]); // loaded clip JSONs, played in order
  const clipIdxRef = useRef(0);
  const frameIdxRef = useRef(0);
  const accRef = useRef(0);
  const lastTimeRef = useRef(0);
  const fadeRef = useRef({ t: 1, from: new Map() });
  const clipCacheRef = useRef(new Map());
  const idlePoseRef = useRef(null);
  const finishedRef = useRef(false);
  const rafRef = useRef(null);

  // Playlist identity: a new sentence (same clip URLs or not) must reload.
  const animationSignature = `${animationUrl || ''}|${(animationClips || [])
    .map((clip) => clip.url)
    .join(',')}`;
  // Derived, not state: whether this result has anything to play.
  const hasAnimation = !!(animationUrl || (animationClips && animationClips.length));

  // --- three.js setup -------------------------------------------------------
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0c10);

    const camera = new THREE.PerspectiveCamera(
      45,
      container.clientWidth / container.clientHeight,
      0.1,
      100
    );
    camera.position.set(0, 1.2, 2.6);
    camera.lookAt(0, 1.2, 0);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.appendChild(renderer.domElement);

    const ambient = new THREE.AmbientLight(0xffffff, 0.5);
    scene.add(ambient);
    const dir = new THREE.DirectionalLight(0xffffff, 0.9);
    dir.position.set(2, 4, 3);
    scene.add(dir);

    sceneRef.current = scene;
    cameraRef.current = camera;
    rendererRef.current = renderer;

    // Load the VRM avatar model (GLTF-based).
    const loader = new GLTFLoader();
    const cancelModelLoad = loadAvatarModel(
      loader,
      '/avatar/model.vrm',
      (gltf) => {
        const model = gltf.scene;
        model.position.set(0, 0, 0);
        model.scale.set(1, 1, 1);
        scene.add(model);
        modelRef.current = model;

        // Index every bone by name for fast lookup during animation.
        const boneMap = new Map();
        model.traverse((child) => {
          if (child.isBone || child.type === 'Bone') {
            boneMap.set(child.name, child);
          }
        });
        boneMapRef.current = boneMap;

        // Rest pose is the model's T-pose; the idle stance is applied by the
        // idle-pose effect instead (see anim_rest.json).

        model.updateMatrixWorld();
        setModelLoaded(true);
      },
      (err) => {
        console.error('[AvatarView] VRM load error:', err);
        setError('Failed to load avatar model');
      }
    );

    // Capture the pose the avatar is in so a clip join can blend out of it.
    const startFade = (clip) => {
      const boneMap = boneMapRef.current;
      const from = new Map();
      const first = clip && clip.frames && clip.frames[0];
      if (first) {
        first.bones.forEach((entry) => {
          const bone = findBone(boneMap, entry.name);
          if (bone) from.set(entry.name, bone.quaternion.clone());
        });
      }
      fadeRef.current = { t: 0, from };
    };

    // Render loop. Frames advance on elapsed time at each clip's own fps, so a
    // 25 fps bake plays at 25 fps regardless of the display refresh rate.
    // Clips play back to back, in order, and the playlist stops on its last
    // frame. Looping made the last gloss repeat forever, which reads as the
    // avatar being stuck on that word.
    const tick = () => {
      rafRef.current = requestAnimationFrame(tick);

      const now = performance.now();
      const dt = lastTimeRef.current
        ? Math.min((now - lastTimeRef.current) / 1000, 0.25)
        : 0;
      lastTimeRef.current = now;

      const model = modelRef.current;
      const clips = clipsRef.current;

      if (model && clips.length && !finishedRef.current) {
        let clip = clips[clipIdxRef.current % clips.length];
        let frameCount = clip.frameCount || clip.frames.length;
        const fps = clip.fps > 0 ? clip.fps : 25;
        const frameDur = 1 / fps;

        accRef.current += dt;
        if (accRef.current >= frameDur) {
          const steps = Math.floor(accRef.current / frameDur);
          accRef.current -= steps * frameDur;

          let idx = frameIdxRef.current + steps;
          // Step across clip boundaries: a sentence clip is a playlist of
          // one, a composed sentence walks its gloss clips and stops after
          // the last one instead of restarting the sentence.
          while (idx >= frameCount) {
            if (clipIdxRef.current >= clips.length - 1) {
              idx = frameCount - 1;
              finishedRef.current = true;
              break;
            }
            idx -= frameCount;
            clipIdxRef.current += 1;
            clip = clips[clipIdxRef.current];
            frameCount = clip.frameCount || clip.frames.length;
            startFade(clip);
          }
          frameIdxRef.current = idx;
        }

        const frame = clip.frames[frameIdxRef.current % frameCount];
        if (frame) {
          const boneMap = boneMapRef.current;
          const fade = fadeRef.current;
          const k = fade.t < 1 ? Math.min(fade.t / CLIP_FADE_SECONDS, 1) : 1;

          frame.bones.forEach((entry) => {
            const bone = findBone(boneMap, entry.name);
            if (!bone) return;
            TMP_QUAT.set(
              entry.rotation.x,
              entry.rotation.y,
              entry.rotation.z,
              entry.rotation.w
            );
            if (k < 1) {
              const from = fade.from.get(entry.name);
              if (from) {
                bone.quaternion.copy(from).slerp(TMP_QUAT, k);
                return;
              }
            }
            bone.quaternion.copy(TMP_QUAT);
          });

          if (k < 1) fade.t += dt;
          model.updateMatrixWorld();
        }
      }

      renderer.render(scene, camera);
    };
    tick();

    const onResize = () => {
      if (!container || !camera || !renderer) return;
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    };
    window.addEventListener('resize', onResize);

    return () => {
      cancelModelLoad();
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      window.removeEventListener('resize', onResize);
      scene.traverse((object) => {
        if (object.isMesh) disposeModel(object);
      });
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      sceneRef.current = null;
      cameraRef.current = null;
      rendererRef.current = null;
      modelRef.current = null;
      boneMapRef.current = new Map();
    };
  }, []);

  // --- idle pose ------------------------------------------------------------
  // Shown when a sentence has nothing to play. anim_rest.json is a
  // hands-at-sides stance solved from the VRM skeleton by
  // backend/make_idle_pose.py, because the VRM's own rest pose is a T-pose.
  useEffect(() => {
    if (!modelLoaded) return undefined;
    let cancelled = false;
    fetch('/animations/anim_rest.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((clip) => {
        if (cancelled || !clip) return;
        idlePoseRef.current = clip;
        if (!clipsRef.current.length) {
          applyFrame(clip.frames && clip.frames[0], boneMapRef.current, modelRef.current);
        }
      })
      .catch((err) => console.warn('[AvatarView] Idle pose load failed:', err));
    return () => {
      cancelled = true;
    };
  }, [modelLoaded]);

  // --- load the playlist when the sentence's clips change -------------------
  useEffect(() => {
    const urls = (
      animationClips && animationClips.length
        ? animationClips.map((clip) => clip.url)
        : animationUrl
          ? [animationUrl]
          : []
    ).filter(Boolean);

    // Drop the outgoing playlist immediately so a slow fetch cannot keep the
    // previous sentence signing. With nothing baked, show the idle stance
    // instead of freezing on the last frame.
    clipsRef.current = [];
    clipIdxRef.current = 0;
    frameIdxRef.current = 0;
    accRef.current = 0;
    lastTimeRef.current = 0;
    finishedRef.current = false;
    fadeRef.current = { t: 1, from: new Map() };
    setError(null);

    const showIdle = () => {
      const idle = idlePoseRef.current;
      if (!idle) return;
      applyFrame(idle.frames && idle.frames[0], boneMapRef.current, modelRef.current);
    };

    if (!urls.length) {
      showIdle();
      return undefined;
    }

    const cache = clipCacheRef.current;
    const loadClip = (url) => {
      if (cache.has(url)) return Promise.resolve(cache.get(url));
      // Bakes can be replaced at the same URL during development. Keep our
      // bounded session cache, but never populate it from a stale HTTP cache.
      return fetch(url, { cache: 'no-store' })
        .then((r) => {
          if (!r.ok) throw new Error(`Animation not found: ${url}`);
          return r.json();
        })
        .then((clip) => {
          // Bound memory: the cache lives for the page session.
          if (cache.size >= CLIP_CACHE_LIMIT) {
            cache.delete(cache.keys().next().value);
          }
          cache.set(url, clip);
          return clip;
        });
    };

    let cancelled = false;
    Promise.all(urls.map(loadClip))
      .then((loaded) => {
        if (cancelled) return;
        clipsRef.current = loaded;
        clipIdxRef.current = 0;
        frameIdxRef.current = 0;
        accRef.current = 0;
        lastTimeRef.current = 0;
        finishedRef.current = false;
        // Blend from whatever pose is on screen into the new first clip.
        fadeRef.current = { t: 0, from: new Map() };
        const first = loaded[0] && loaded[0].frames && loaded[0].frames[0];
        if (first) {
          first.bones.forEach((entry) => {
            const bone = findBone(boneMapRef.current, entry.name);
            if (bone) fadeRef.current.from.set(entry.name, bone.quaternion.clone());
          });
        }
      })
      .catch((err) => {
        if (cancelled) return;
        console.error('[AvatarView] Animation load error:', err);
        setError('Failed to load animation');
      });

    return () => {
      cancelled = true;
    };
    // Keyed by the playlist identity (a string), not the props: the backend
    // returns a fresh array on every response, so an array dep would refetch
    // the same clips on every parent render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [animationSignature]);

  if (error) {
    return (
      <div className="flex w-full flex-col items-center gap-3">
        <div className="flex aspect-[4/3] w-full max-w-[480px] items-center justify-center rounded-xl border-2 border-dashed border-red-500/30 bg-[#141619]/80 relative overflow-hidden">
          <div className="text-center px-6">
            <svg className="w-8 h-8 mx-auto mb-2 text-red-400/70" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clipRule="evenodd"/></svg>
            <p className="text-red-300 text-sm">{error}</p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex w-full flex-col items-center gap-3">
      <div
        className="relative flex aspect-[4/3] w-full max-w-[480px] items-center justify-center rounded-xl border border-[#2C3038] bg-[#141619]/80 overflow-hidden shadow-[0_4px_24px_rgba(0,0,0,0.3)]"
        ref={containerRef}
      >
        {!modelLoaded && (
          <div className="pointer-events-none absolute inset-0 z-10 flex flex-col items-center justify-center px-6 text-center">
            <svg className="animate-spin w-8 h-8 mb-2 text-[#7AB8A4]" viewBox="0 0 24 24" aria-hidden="true">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
            </svg>
            <span className="text-sm text-[#7AB8A4]">Loading avatar…</span>
          </div>
        )}
        {modelLoaded && hasResult && !hasAnimation && (
          <div className="pointer-events-none absolute inset-0 z-10 flex flex-col items-center justify-center px-6 text-center">
            <svg className="w-8 h-8 mb-2 text-[#9A9E9C]/50" fill="currentColor" viewBox="0 0 20 20"><path d="M2 10a8 8 0 018-8v8H2zm16 0a8 8 0 01-8 8v-8h8zM10 2a8 8 0 00-8 8h8V2z"/></svg>
            <p className="text-sm text-[#9A9E9C]">No baked sign for this sentence</p>
            <p className="text-xs text-[#9A9E9C]/70 mt-1">Gloss text only — check the translation panel</p>
          </div>
        )}
      </div>
      {hasAnimation && animationClips && animationClips.length > 0 && (
        <p className="text-center text-xs text-[#9A9E9C] max-w-[480px] px-2">
          Experimental gloss-by-gloss: {animationClips.map((c) => c.kind === 'fingerspelling' ? `${c.letter} (${c.gloss})` : c.gloss).join(' · ')}
        </p>
      )}
    </div>
  );
}
