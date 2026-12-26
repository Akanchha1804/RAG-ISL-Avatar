# One-click local ISL Avatar launch

On the Windows project PC, double-click **Run ISL Avatar.bat** or the
**ISL Avatar Translator** desktop shortcut. The launcher starts Docker Desktop
when necessary, resumes only the existing verified `isl-release-qa` database,
backend and frontend containers, checks readiness, and opens
http://127.0.0.1:8082/ in your default browser. If the application is already
running, it opens immediately without starting duplicate services.

No building, pulling, model downloading, training, pruning, database reset,
or Unity bake is performed. A cold start may take several minutes to load
the models. The release is local to this PC. If it was removed or you are using
a new PC, follow the Docker setup in README.md or the existing native
`start-dev.bat` instructions first.

Closing the browser does not stop the containers. If desired, stop just the
three ISL release containers from Docker Desktop, not other projects.

The local release uses docker-compose.local-release.yml to allow only the
explicit loopback addresses at port 8082 for browser WebSockets while retaining
production credentials, privacy, and readiness requirements. Public deployments
must never use this local override; their origins still require HTTPS.
