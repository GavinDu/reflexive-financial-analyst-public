# RFA qualification workflow concurrency

The offline qualification workflow uses a concurrency group composed of the workflow name, pull-request number (or Git ref for non-PR events), and event name.

- A newer commit to the same pull request supersedes only the older run for that pull request and event.
- Different pull requests use different groups and do not cancel one another.
- Pushes to `main` are grouped by the main ref and push event; a newer main push supersedes an older main push.
- Scheduled runs and manual `workflow_dispatch` runs have distinct event suffixes. They do not cancel a push, a pull-request run, or one another.
- The workflow still records the exact tested HEAD SHA in qualification receipts. Cancellation never makes an incomplete run a passing qualification.
- Dependency provisioning may access package indexes; the qualified application and synthetic E2E phase remains OS-network-isolated and paper-only.

This policy is scoped to `.github/workflows/tests.yml`. It does not change required checks, offline guarantees, or least-privilege workflow permissions.
