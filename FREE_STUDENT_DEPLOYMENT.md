# Free student deployment for Mini

There is no dependable free third-party GPU service that will keep a private
Mini model online 24/7. The no-cloud-bill option is to run the model on the
Windows computer that already hosts Mini and give Vercel a stable HTTPS route.
The computer must stay powered, awake, and connected to the internet.

This keeps the current Vercel dashboard and PostgreSQL database. Only
OpenAI-compatible inference requests go through the tunnel. Mini stays bound
to `127.0.0.1`, and the tunnel forwards requests to that loopback service.

## Get a hostname

If you already own a domain on Cloudflare, create a named tunnel with a
hostname such as `mini.example.com`. The GitHub Student Developer Pack also
lists some first-year domains. Check renewal terms if you use a student domain.

Without a domain, [ngrok's free plan](https://ngrok.com/docs/pricing-limits/free-plan-limits)
assigns a fixed development hostname to your account. Sign in and configure
the agent with your account token on the Mini host. From `mini-ai-model`,
start the agent using the hostname assigned to your account:

```powershell
ngrok http http://127.0.0.1:8000 --url https://YOUR-HOST.ngrok-free.dev --traffic-policy-file .\scripts\ngrok-inference-policy.yml --inspect=false
```

The checked-in policy exposes only `GET /v1/models` and `POST /v1/chat/completions`.
Mini requires its inference key for both routes. Studio and its administration
routes are available only locally. Cloudflare Quick Tunnels get a new address
when restarted.

## Start Mini privately

First, install the reviewed Qwen2.5 1.5B model in Mini Studio on this computer
and confirm it can load locally. Then run PowerShell from the `mini-ai-model`
folder:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\start_public_inference.ps1 -TunnelHostname mini.example.com -RestartOnExit
```

Use the real hostname from your tunnel instead of `mini.example.com`. The
script keeps Mini loopback-only, sets the exact allowed hostname, enables the
reviewed startup model, and creates a separate 48-byte inference key the first
time it runs. On Windows, that key is encrypted with DPAPI for your account;
the initial key is copied to the clipboard so you can save it directly as the
Vercel secret. Never add it to Git.

`-RestartOnExit` relaunches Mini after a crash and backs off between rapid
failures. For unattended restarts while Windows is signed in, create separate
Task Scheduler tasks for the Mini and ngrok commands. Run both at logon under
the Windows account that owns the encrypted key and ngrok configuration. Use
absolute paths for the Mini script and the ngrok policy file. Set each task to
restart on failure, remove its execution time limit, and set its multiple
instance policy to **Do not start a new instance**. Disable the battery stop
condition if the computer should continue to serve chat while unplugged.
When starting the tasks for the first time, stop any manually launched Mini
and ngrok processes so the tasks can take over the port and tunnel hostname.

If clipboard access failed, copy the protected credential to the clipboard
from the same Windows account with:

```powershell
(Import-Clixml "$env:LOCALAPPDATA\MIE\inference-api-key.xml").GetNetworkCredential().Password | Set-Clipboard
```

For Cloudflare, route the named hostname to `http://127.0.0.1:8000` and run
the authenticated `cloudflared` connector as a Windows service. Keep the local
Mini bind on loopback.

## Point Vercel at Mini

After the tunnel is healthy, set these production variables in Vercel:

```text
AI_LOCAL_ONLY=0
AI_DEFAULT_BACKEND=openai_compatible
AI_DEFAULT_MODEL=qwen2.5-1.5b-instruct-q4_k_m
AI_OPENAI_COMPAT_URL=https://mini.example.com/v1
AI_OPENAI_COMPAT_KEY=<paste the generated key as a Vercel secret>
AI_ENFORCE_MODEL_POLICY=1
```

Use the tunnel's actual hostname. After redeploying, check that
`/api/health/` reports `inference_status: ready`. Then sign in and submit a
message in **Chat**. Mini's own `/health` route is available on `127.0.0.1:8000`.
Use the Vercel health route to check readiness from another computer. **Runs**
still handles agent tasks. When the host sleeps
or loses its connection, the health endpoint returns HTTP 503 and the Chat page
reports unavailability. The dashboard and database can stay online.

The **Mini health monitor** workflow checks this same deployed route every
15 minutes. It retries a failed check twice and shows the database and Mini
status in the GitHub Actions run summary. It uses the public readiness route
and needs no inference key or other secret. A failed run means the production
dashboard did not confirm model readiness. You can also run it manually from
the repository's **Actions** tab. GitHub may delay scheduled runs and may
disable schedules after 60 days without repository activity.

## Student offers and their limits

- Azure for Students currently includes $100 in Azure credit with no card at
  signup for eligible full-time university students. It is a time-limited
  credit balance, not free permanent GPU hosting; Azure says the subscription
  is disabled when the credits are exhausted unless you choose to upgrade.
- Modal Starter currently includes $30 of monthly compute credits and scales
  idle Functions down to zero. GPU use requires a valid payment method, so use
  it only with a strict spend limit if a card is acceptable. It is suited to
  intermittent demos, not 24/7 warm inference.
- Hugging Face ZeroGPU's free personal tier currently has a small daily GPU
  quota and queue priority. It is suitable for short demos, not as Mini's
  always-available inference backend.
- GitHub Copilot, Codespaces, and GitHub Actions help with coding and CI. They
  do not provide a durable always-on model server.

Recheck each provider's current limits before relying on student credits; the
offers and quotas can change.
