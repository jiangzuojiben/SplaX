# Pull request checks and Codex review

Open a PR against `master`. Keep it in draft while iterating. When you mark
it ready, GitHub Actions checks the current revision, even without another push.
Wait for **PR CI** to pass before merging. Codex feedback is advisory, including
when the service is unavailable.

## What runs

[Pull request checks](../.github/workflows/pr-ci.yml) uses a single job named
`PR CI`. Steps share one build directory and fail the job on the first error.
The job runs on GitHub-hosted Ubuntu with read-only repository access and no
model credentials. Fork and bot PRs use the same selection rules. GitHub may
require a maintainer to approve a run from a fork.

| Change | Checks |
| --- | --- |
| Draft created or updated | No runner work. The skipped draft job has a different name. |
| Ready, reopened, or updated PR | Test the selector and compare the whole PR to its merge base. Cancel superseded runs, including on conversion back to draft. |
| Only [listed documentation](../tools/ci/pr-scope.mjs), including the root README and AGENTS.md | Report the selection without installing or compiling Rust. |
| Scene index or guides under `Contents/` | Check scene documentation, the editor sync hook, and preset round trips. |
| `docs/AGENT_MODELING_SKILL.md` | Validate the MCP fallback as UTF-8 with a heading and body. Run core checks. |
| Code | Check the workspace on the host and the runtime without default features. Run Core, ECS and Luau unit tests, architecture constraints and SDK declaration sync. |
| Scenes, scripts, other assets and engine crates | Add scene tests because component definitions can change serialization. |
| Editor, Studio, Harness, core i18n or locale tables | Add editor language switching and translation integrity tests. |
| Cargo manifests, lockfile, CI, unclassified paths | Run core and both additional suites. |

Mixed changes combine the relevant checks. Renames count as a removal and
an addition. Git errors fail the run. A missing or renamed regression test
fails the exact-test count check. Avoid CI skip directives in commit messages
because [skipping a required workflow can leave it pending](https://docs.github.com/en/pull-requests/how-tos/merge-and-close-pull-requests/troubleshooting-required-status-checks).

The host check does not validate device-specific code or execute GPU rendering
and physics tests. Use the [platform workflow](../.github/workflows/multiplatform-build-verify.yml)
for manual builds and release tags, and run hardware-specific tests on a
suitable machine as described in the [verification suite](../README.md#1-run-verification-suite).

## Reproduce checks locally

From the repository root, use Node.js 20+, Git, stable Rust and Bash. The
workflow lists the Linux system packages. The last command runs every named
regression test. Set individual flags to `false` to reproduce a smaller run.

```bash
node --test tools/ci/pr-scope.test.mjs
cargo check --locked --workspace
cargo check --locked -p engine-runtime --no-default-features
cargo test --locked --lib -p engine-core -p engine-ecs -p engine-script -- --test-threads=1
CORE=true SCENES=true EDITOR=true bash tools/ci/pr-tests.sh
```

## Enable enforcement on GitHub

1. Confirm that [branch protection is available](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)
   for this repository. GitHub Free supports it for public repositories.
2. Run the workflow on a ready PR targeting `master` and verify a successful
   `PR CI` on the latest revision before requiring the check.
3. In the repository's branch protection settings, require a pull request
   and the **PR CI** status from GitHub Actions on `master`. Leave administrator
   bypass available for emergencies. Keep force pushes and deletions disabled.
   No Codex result or second person's approval is required.
4. Verify with a non-admin account that a failed required check blocks merging
   and a subsequent successful commit clears the block. Check that a draft
   starts no build, marking it ready starts one, and a README-only change
   finishes without Cargo. Test a scene guide change separately.

## Enable native Codex review

Connect the repository in [Codex code review settings](https://chatgpt.com/settings/code-review).
Select **Follow personal preferences** for SplaX. Each contributor chooses
automatic review and its trigger for their own PRs. This setting does not
guarantee coverage by branch origin. The CI draft and documentation filters
apply only to Actions.

To request a review or re-review, comment `@codex review` on the PR. Check
that Codex responds on a representative change and applies the
[engine review rules](../AGENTS.md). See the
[native review guide](https://learn.chatgpt.com/docs/third-party/github)
for account access and triggers. No OpenAI API key belongs in the workflow.
