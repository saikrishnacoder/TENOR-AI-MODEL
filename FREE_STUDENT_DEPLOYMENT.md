# Free student deployment for Mini

There is no dependable free third-party GPU service that will keep a private
Mini model online 24/7. The no-cloud-bill option is to run the model on the
Windows computer that already hosts Mini and use a named Cloudflare Tunnel to
give Vercel a stable HTTPS route. The computer must stay powered, awake, and
connected to the internet; it uses your own hardware and electricity.

This keeps the current Vercel dashboard and PostgreSQL database. Only
OpenAI-compatible inference requests go through the tunnel. Mini stays bound
to `127.0.0.1`, and the tunnel forwards requests to that loopback service.

## Get a hostname

If you already own a domain, you can use a hostname such as
`mini.example.com`. Otherwise, the GitHub Student Developer Pack currently
lists select free domains from Name.com and a standard `.TECH` domain for one
year. Confirm the offer's renewal terms before depending on it. Add the domain
to a free Cloudflare account so Cloudflare can publish a named tunnel route.

Cloudflare's named tunnel needs a domain on Cloudflare for a stable public
hostname. Quick Tunnels provide temporary URLs and are intended for previews,
not a route you want to keep. Follow Cloudflare's official tunnel setup guide
to create a named tunnel and install `cloudflared` as a Windows service.

## Start Mini privately

First, install the reviewed Qwen2.5 1.5B model in Mini Studio on this computer
and confirm it can load locally. Then run PowerShell from the `mini-ai-model`
folder:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\start_public_inference.ps1 -TunnelHostname mini.example.com
```

Use the real hostname from your tunnel instead of `mini.example.com`. The
script keeps Mini loopback-only, sets the exact allowed hostname, enables the
reviewed startup model, and creates a separate 48-byte inference key the first
time it runs. On Windows, that key is encrypted with DPAPI for your account;
the initial key is copied to the clipboard so you can save it directly as the
Vercel secret. Never add it to Git.

If clipboard access failed, copy the protected credential to the clipboard
from the same Windows account with:

```powershell
(Import-Clixml "$env:LOCALAPPDATA\MIE\inference-api-key.xml").GetNetworkCredential().Password | Set-Clipboard
```

In Cloudflare's named tunnel, route the public hostname to
`http://127.0.0.1:8000`. Keep the `cloudflared` Windows service running. Do not
forward port 8000 directly from your router.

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

Use the actual tunnel hostname. Redeploy Vercel and test with
`python manage.py check_launch --probe-inference`, then sign in and send a
dashboard chat. If the Windows computer sleeps or loses internet, inference
will be unavailable until it returns. The Vercel dashboard and database can
remain online while Mini is offline.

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
