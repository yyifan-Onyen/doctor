# Vendored third-party code of the learning baselines (pinned, unmodified)

| Directory | Source | Pin | License | Used by |
|---|---|---|---|---|
| `gepa/` | PyPI `gepa` 0.1.4 (wheel `gepa-0.1.4-py3-none-any.whl`, sha256 `12b97103...c353f532`; upstream https://github.com/gepa-ai/gepa tag v0.1.4 = 8b0ce6cd) | 0.1.4 | MIT (`gepa/LICENSE`) | row 7, `hrsi/baselines/gepa_row.py` |
| `ace/` | https://github.com/ace-agent/ace (authors' code) | commit 82709de0 (2026-08-24) | Apache-2.0 (`ace/LICENSE.txt`) | row 8, `hrsi/baselines/ace_row.py` |

Copied 2026-12-03 instead of installed into the frozen conda env (no env rebuild while runs are active); imported by
putting this directory (gepa) or `ace/` (ace) first on sys.path. Original archives: `<RAID>/downloads/gepa-pypi/`,
`<RAID>/downloads/ace-src/repo/`. No file here is edited; adaptations live in the `*_row.py` modules.
