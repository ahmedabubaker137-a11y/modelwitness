# Full Python deployment

The existing Sites URL serves the private evidence viewer. The complete FastAPI,
training worker, authentication database and dataset/model storage require a Python
container host. `Dockerfile` serves the frontend and backend from the same origin,
so browser sessions, CSRF and dataset ownership retain their tested contracts.

`render.yaml` is a JSON-form YAML Blueprint for a single Docker service with 2 GiB
RAM, a 1 GiB persistent state disk, generated runtime secrets, secure cookies and
deployment after CI checks pass. It deliberately uses a persistent paid instance:
[Render free services lose local files on restart and cannot attach persistent disks](https://render.com/docs/free).
An authenticated Render connection and explicit spending approval are required
before creating this service. No paid deployment has been authorized or created.
The exact quote must be checked in the selected account before provisioning.

The Blueprint can be reviewed and checked against the
[official schema](https://render.com/schema/render.yaml.json). Generated credentials
belong in Render's secret environment settings, not Git or the deployment archive.
The owner signs in as `owner` with the generated administrator password, then can
issue a personal API token. The service requires one instance while SQLite and the
local worker supervisor own the state directory.

Before declaring hosting complete, run `scripts/container_smoke.py` with
`MODELWITNESS_SMOKE_URL` set to the exact HTTPS service URL and the API key supplied
only in process environment. Exercise upload, spawned training, all report exports,
interventions and authenticated ownership. Restart the service and verify that
datasets, users and completed jobs persist. Record the provider's deployment ID,
source commit, URL and real test outcomes. A valid Blueprint alone is not evidence
that a service exists or works.

For an existing authorized Linux host, `docker compose up --build` uses the same
tested image with read-only root, an owned data volume, bounded temporary storage,
2 GiB memory / 2 CPU / 128 PID limits, dropped capabilities and a loopback port.
The operator must provide TLS termination and preserve the volume. Configure
resource/egress/backup policies appropriate to that actual host; do not claim an
SLA or encryption configuration from this example.
