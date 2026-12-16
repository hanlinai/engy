# Kimi Vendor Verifier results

Engy's public endpoint (`https://api.engy.ai/v1`) run through the full
[Kimi Vendor Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier)
(KVV, revision `2839935`), thinking mode, effort `max`.

## kimi-k3.1-pro (2026-12-11 to 2026-12-13 UTC)

| | OCRBench | MMMU Pro Vision | BEAM (1M) | DeepSWE | ToolCall bench |
|---|---|---|---|---|---|
| **Engy** | 0.882 | 0.837 | 0.3893 | 0.743 | 0.989 |
| Moonshot official | 0.872 | 0.841 | 0.3917 | 0.755 | 0.972 |

Pre-flight API checks: 903 / 904 passed. The one failure (`temperature=0.6`
in thinking mode) fails the same way on the official Moonshot API; see
[KVV#36](https://github.com/MoonshotAI/Kimi-Vendor-Verifier/pull/36).

**Downloads** ([release](https://github.com/hanlinai/engy/releases/tag/kvv-k3.1-pro-20261216)):

- [Report (PDF)](https://github.com/hanlinai/engy/releases/download/kvv-k3.1-pro-20261216/Engy-KVV-report-kimi-k3.1-pro.pdf)
- [Raw results, 309 MB](https://github.com/hanlinai/engy/releases/download/kvv-k3.1-pro-20261216/engy-kvv-kimi-k3.1-pro-20261216.tar.gz)
  ([sha256](https://github.com/hanlinai/engy/releases/download/kvv-k3.1-pro-20261216/engy-kvv-kimi-k3.1-pro-20261216.tar.gz.sha256)):
  inspect-ai `.eval` logs for OCRBench / MMMU Pro / ToolCall, BEAM answers
  and judge scores, pre-flight junit reports.
- [DeepSWE raw results, 31 MB](https://github.com/hanlinai/engy/releases/download/kvv-k3.1-pro-20261216/engy-kvv-kimi-k3.1-pro-20261216-deepswe.tar.gz)
  ([sha256](https://github.com/hanlinai/engy/releases/download/kvv-k3.1-pro-20261216/engy-kvv-kimi-k3.1-pro-20261216-deepswe.tar.gz.sha256)):
  per-task agent trajectories, graded patches and verifier output for all 113 tasks.
- [DeepSWE attempt log, 0.6 MB](https://github.com/hanlinai/engy/releases/download/kvv-k3.1-pro-20261216/engy-kvv-kimi-k3.1-pro-20261216-deepswe-attempts.tar.gz)
  ([sha256](https://github.com/hanlinai/engy/releases/download/kvv-k3.1-pro-20261216/engy-kvv-kimi-k3.1-pro-20261216-deepswe-attempts.tar.gz.sha256)):
  every attempt per task, including the 64 first-pass environment errors and their single re-runs.
