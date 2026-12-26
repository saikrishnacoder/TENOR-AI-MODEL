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
assigns a fixed development hostname to your account. Sign in, configure the
agent with your account token on the Mini host, and run
`ngrok http http://127.0.0.1:8000`. Use the HTTPS hostname shown by ngrok and
keep the agent running. Cloudflare Quick Tunnels are suitable for temporary
tests and get a new address when restarted.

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
failures. To start it at Windows logon, run the same command from a Task
Scheduler task under the Windows account that owns the encrypted key.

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
message in **Chat**. **Runs** still handles agent tasks. When the host sleeps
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
