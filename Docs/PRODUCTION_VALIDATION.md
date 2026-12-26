# Production release validation — 2026-12-26

This is an engineering release record, not linguistic certification.

## Verified locally

- Backend: 382 regression tests passed with the original locked runtime. The
  lengthy full-corpus evaluation script was mistakenly included in pytest
  discovery; the testpaths configuration now scopes discovery to actual tests.
  After adding upload duration and bounded inference, 36 focused STT and
  security tests also passed. After the dependency upgrades, 167 focused Linux-container regression tests passed against the exact patched release runtime.
- Frontend: 46 tests passed, lint passed, production build passed; release
  output approximately 34 MB. Only the current palm-pose Unity WebGL build and
  its selected VRM skin ship; retired builds and QA pages return HTTP 404.
- Docker: isolated QA project created without replacing existing stacks. Fresh
  migrations 001–005 applied and seeded 101 sentences/4,784 signs. PostgreSQL
  backup restored into a separate QA database with matching revision/counts.
- Production readiness: HTTP 200 and all ten checks passed (database, sentence
  mapping, landmarks, animations, VRM, T5, RAG encoder, Hindi MT, Whisper, and
  canonical gloss coverage). The 101 mapped sentences cover 149 unique canonical
  glosses; this is asset coverage, not linguistic accuracy.
- Production API: unauthorized admin reads rejected; legacy avatar broadcast
  socket rejected; public ratings disabled; approved-origin pipeline WebSocket
  returned the expected sign order. English, Hindi, and synthetic English audio
  were translated successfully and produced baked playback. A synthetic phrase
  "Hello, how are you?" was transcribed correctly; no personal audio was recorded. The patched runtime completed the full speech-to-sign request in 70.8 seconds on the shared Windows/Docker CPU machine; warm STT alone took 28.66 seconds for the 2.28-second sample. Interactive voice latency remains a performance acceptance gate for the intended host. A 3-client, 9-request text smoke exercise returned HTTP 200 for every request in 2.78 seconds overall (0.22–1.70 seconds each), not a sustained load test.
- Browser: actual Unity-only container preview played Hindi MORNING/GOOD;
  desktop and narrow viewport controls validated. The patched Unity browser frontend also loaded and played CONGRATULATIONS. On mobile the requested
  translation moves the signing viewport into view.
- Privacy: after test requests, the isolated PostgreSQL database had zero
  translation history, session records and ratings. Existing databases were
  not purged or altered.
- Frontend npm runtime dependency audit: zero reported advisories.
- Initial Docker runtime OSV audit found affected filelock, nltk, pip,
  setuptools and transformers versions. Security patch versions were selected
  from official OSV records and verified available on PyPI. A dependency
  conflict with sentence-transformers 6.1.0 was discovered; update the
  sentence-transformers/Hub compatibility pair with the patched Transformers. Patched versions installed cleanly (pip check passed). The repeat OSV query of all 91 installed Docker Python packages returned zero affected packages.
- The initial Docker cold build was interrupted by Docker Desktop/daemon reconnect. The subsequent canonical Dockerfile build completed successfully (image digest sha256:c9cceef4ac5171a8c9728f4d85e28bc542e6158df0a4b4439ceb6c526d883bb9; 5.56 GB). A separate loopback smoke container served health HTTP 200, expected strict readiness HTTP 503 without models/DB/landmarks, VRM HTTP 200 and mounted rest animation HTTP 200. pip check passed, and OSV scan of all 91 packages returned zero affected packages. Only that test container was stopped. Fresh remote CI remains to be verified after committing; no commit/push was made.

## Still needed before a broad public launch

- Confirm source footage, extracted landmarks, model and VRM rights/consent.
- Review signs with native ISL experts/Deaf users; close five missing dictionary
  recordings and validate fingerspelling/non-manual markers and grammar.
  Some extreme wrist folds remain in the current mesh. Numerical playback
  coverage is not a certificate of intelligibility or natural anatomy.
- Formal WCAG 2.2 AA/accessibility and representative comprehension testing;
  sustained concurrency/load measurements on the intended production host.
- Choose a host and HTTPS domain, configure the production secrets and edge
  proxy, and validate the actual public deployment and rollback process.
- No public endpoint was published, no real user data was deleted, no images
  or existing volumes were pruned, and no GitHub commit/push was made.
