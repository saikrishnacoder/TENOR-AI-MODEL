# Release rights checklist

## Current licensing scope

- **Django dashboard and root project.** The public repository has no
  repository-wide licence grant for this code. Confirm contributor permissions
  before choosing a licence or authorising redistribution. GitHub documents
  the permissions that apply to public repositories. [GitHub licensing guide](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
- **Mini releases.** The engine and Studio use Apache-2.0. The bundled evaluation
  fixtures declare CC0-1.0 in their metadata. The Studio notices retain the
  Lucide and Feather attributions and their separate terms. [Mini licence](mini-ai-model/src/mie/studio/assets/LICENSE.txt) · [Studio notices](mini-ai-model/src/mie/studio/assets/third-party-notices.txt) · [Evaluation fixtures](mini-ai-model/src/mie/resources/evaluation/datasets)
- **Repository examples.** The Mini example documents and synthetic training
  examples are in the source checkout. The published Mini archives and the
  Vercel deployment exclude the example folder. Record the source and reuse
  permission for any example you plan to redistribute separately. [Examples](mini-ai-model/examples) · [Mini package check](mini-ai-model/scripts/check_release.py) · [Vercel exclusions](.vercelignore)
- **Model downloads.** The two downloadable Qwen2.5 GGUF entries declare
  Apache-2.0 at the publisher. The Mini archives carry catalog metadata and
  checksums. Redistributing the actual weights requires following the
  publisher’s licence for the exact checkpoint. [Qwen 1.5B licence](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/LICENSE) · [Qwen 0.5B licence](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/LICENSE)

## What ships

| Release | Included | Separate review |
| --- | --- | --- |
| Mini wheel and source archive | Engine, Studio, model metadata, evaluation resources, Apache 2.0 text and [icon credits](mini-ai-model/src/mie/studio/assets/third-party-notices.txt) | Weights, operator documents, training sets and runtime dependencies |
| Vercel | Django dashboard, REST API, server dependencies and [browser notices](static/notices/third-party.txt) | Mini runs separately. Sharing the server image or a desktop installer requires a review of the exact bundled libraries. |
| Adapter export | Adapter, provenance metadata and the Apache licence for applicable base models | The exporter records user-supplied dataset terms. It cannot establish permission to train or distribute. |

## Before opening access

1. Confirm rights to the code, sample files, evaluation material and branding.
   Retain contributor permissions and evidence for third-party content. The
   Mini licence does not grant rights to the rest of this repository. No
   trademark search or ownership verification is implied.
2. Verify the intended model, revision, checksum and licence. The reviewed
   downloads are Qwen's [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/LICENSE)
   and [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/LICENSE)
   GGUF releases. If distributing weights or changes, follow
   [Apache 2.0 section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution).
   Keep applicable notices and mark modified files. Check the terms again if
   changing providers or versions.
3. Review the actual runtime configuration as well as the catalogue.
   [Llama 3.2](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
   and [Gemma](https://gemma.ai/resources/terms/) have additional requirements
   for covered services. Production Django checks exact model identifiers
   independently of editable registry flags. Mini's production loader also
   checks the approved GGUF origin, licence and SHA-256 digest before use.
   External providers and other development backends require their own
   verification of the weights they actually serve.
4. Document the source, permitted uses and credits for every uploaded corpus
   and dataset. Review generated and retrieved passages before publication.
   Establish a contact for rights complaints and a process to remove disputed
   material. Do not rely on a model licence to clear individual outputs.
   In production, training requires a recorded permission tied to the
   dataset content. Reimporting dashboard records clears that confirmation.
   Mini rechecks permissions before training, export and export download.
   Confirmation records the operator's statement and cannot prove ownership.
5. Open both notice links from Studio and the public dashboard. When changing
   dependencies, check the exact static assets collected by Django and update
   notices. Keep server packages private. A separate binary distribution
   needs its own inventory, including native libraries and applicable LGPL,
   MPL and other source or relinking obligations.

## Repeating the package check

From the Mini source directory, build into an empty output directory.

```sh
python -m build --outdir dist
python scripts/check_release.py dist
```

CI checks both archives for notices, the reviewed download origins, and
unexpected files such as weights or local databases. It cannot establish
authorship or general legal clearance.
