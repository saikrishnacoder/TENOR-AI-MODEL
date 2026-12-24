# Release rights checklist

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
