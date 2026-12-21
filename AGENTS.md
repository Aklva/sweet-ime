# Repository Guidelines

## Project Structure

Sweet IME is a Rust 2024 workspace for Windows, Linux (fcitx5), and Android.

- `crates/engine` contains the shared conversion engine and input session. `crates/zenz` implements neural reranking. The `dictc` and `cli` crates compile dictionaries and evaluate conversions.
- `crates/tsf` implements Windows TSF and the candidate window as `sweet_tsf_core.dll`. The registered entry DLL in `crates/tsf-shim` loads the core named in `core.txt` and switches running apps to a new core on focus.
- `crates/fcitx5` contains the Linux addon's Rust C ABI and CMake-built C++ frontend. The Nix flake and Linux tarballs package both frontends, the dictionary, and the settings app.
- `crates/ibus` contains the IBus engine, a C frontend on libibus over the same Rust C ABI. IBus draws its candidate window, so the Sweet IME look does not apply there.
- `crates/android` provides the Rust JNI bridge. `android/` contains the Android keyboard, settings, and APK build script.
- The `settings` and `ui` crates provide the desktop settings app and shared widgets. `crates/installer` packages the Windows app.

Unit tests live alongside source, integration tests under `crates/*/tests`, and the TSF harness under `crates/tsf/examples`.

## Build and Development

Use stable Rust with MSVC on Windows. Run `rustup target add i686-pc-windows-msvc` for the 32-bit DLL. Put the Mozc checkout under `third_party/mozc-data` and use the revision pinned in `.github/workflows/windows.yml` to match CI.

- `powershell -ExecutionPolicy Bypass -File scripts/build.ps1` builds both DLLs, stages `dist/`, and verifies `out/SweetIME-Setup.exe`.
- Build `data/system.dict` with `./scripts/build-dictionary.ps1 -Output data/system.dict` or copy it from `dist/system.dict`. Run `cargo test --locked --workspace --all-targets -- --test-threads=1` to match CI. Serial execution avoids CPU contention in dictionary-backed tests that exercise time-limited typo correction.
- On Linux, `nix build` builds both frontends, the dictionary, and the settings app. Run `nix develop .#fcitx5-test --command sh crates/fcitx5/tests/run-dbus-harness.sh result` for fcitx5 or `nix develop .#ibus-test --command sh crates/ibus/tests/run-ibus-harness.sh result` for IBus.
- Build the IBus engine with `cmake -S crates/ibus -B build-ibus` (needs `libibus-1.0-dev`). Install it and run `sh crates/ibus/tests/run-ibus-harness.sh <prefix> data/system.dict` to check it in a private ibus-daemon.
- Build the Android APK with `powershell -ExecutionPolicy Bypass -File android/build.ps1`. Add `-Install` when testing on a connected device or emulator. See the README for the SDK and toolchain requirements.
- After a release build, run `cargo run --locked --release -p sweet-tsf --example harness` for in-process Windows input checks. Set `SWEET_IME_DICT` and `SWEET_IME_ZENZ` to the generated dictionary and local model if needed.
- Use GitHub Actions for full cross-platform builds and installer artifacts. Local Cargo builds and tests can regenerate the contents of `target/debug`.

## Coding and Testing

Use four-space Rust indentation, `snake_case` for functions, modules, and descriptive test names, and `UpperCamelCase` for types. Use rustfmt on edited Rust code and keep formatting changes scoped. Keep shared conversion logic in `engine` and platform integration in the corresponding frontend.

Follow `DESIGN.md` for the look of the settings app and candidate windows. Keep the current look as the default: a new display option defaults to today's look, and settings or theme files without the option keep it too.

Use Rust's built-in test framework. Dictionary-backed session tests skip without `data/system.dict`. Model-backed tests need the local zenz files. For ranking changes, compare before-and-after accuracy and latency using the CLI `eval` command. Keep generated dictionaries, model files, and build outputs out of Git.

## Commits and Pull Requests

Use GitHub Flow. Create a short-lived branch from the latest `main` for each change and open a PR into `main`. Use short, imperative commit subjects such as `Fix delayed candidate layout`. Describe the behavior change, link related issues when available, and list the checks you ran. Include screenshots for visual changes and benchmark results for performance work.

Merge PRs into `main` with a merge commit (`gh pr merge <n> --merge`) to preserve contributor commits. Delete the work branch after merging. When carrying a contribution in a separate PR, link the original PR in the description for release attribution. If you must recreate a commit, add a `Co-authored-by: Name <email>` trailer using the original author's commit email or GitHub noreply address.

GitHub Actions tests Windows, Android, and Linux. Enable auto-merge per PR when requested to merge after checks. The protected `main` branch requires six platform CI checks and allows only merge commits. Keep the PR branch up to date with `main`.

A ruleset also requires one approving review on `main` from someone other than the last pusher. Approve a collaborator's PR before merging it. Repository admins can bypass the review only: merge their own PRs with `gh pr merge <n> --merge --admin` after the checks pass. The checks still apply, and auto-merge waits for a review.

Review the latest diff yourself before merging or enabling auto-merge. Pullfrog reviews are optional. Do not wait for `pullfrog-approval` or request a rerun if Pullfrog skips a PR, fails, or reaches its usage limit. Check any available review summaries and inline comments after each push. Fix each valid finding or reply to explain why you skipped it. Never tag a release from a merge that has unaddressed review comments.

## Conversion Data Feedback

Builds made with `SWEET_IME_ALPHA_FEEDBACK_URL`, stable releases included, upload confirmed conversions after the user consents to `PRIVACY.md` in the settings. A Cloudflare Worker stores each batch in the R2 bucket `sweet-ime-alpha-feedback`. Each object `v2/<sha256>.json` is one upload, `{"schema": 2, "policy": <privacy policy version>, "version": "<app version>", "records": [{"reading", "text", "original"?}]}`, where `original` is present when the user picked another candidate. Objects under `v1/` came from Alpha builds with an invitation and use schema 1 without `policy`. R2 deletes objects after 30 days, so export before counting long-term growth. Use the data only as `PRIVACY.md` allows: to improve the dictionary, ranking, and models. Never publish it.

When `PRIVACY.md` changes in a way users must agree to, bump `POLICY_VERSION` in `crates/engine/src/alpha_feedback.rs`, add the version to `POLICIES` in `contrib/alpha-feedback/worker.mjs`, and deploy the Worker before releasing the client.

- Check what the IME logged and sent on this machine in `%LOCALAPPDATA%\SweetIME\alpha-feedback-debug.log`. It keeps only recent lines, so use R2 for totals.
- Sign in with `npx wrangler login`. Wrangler stores its OAuth token as `oauth_token` in `%APPDATA%\xdg.config\.wrangler\config\Default.toml`, and `GET https://api.cloudflare.com/client/v4/accounts` returns the account ID.
- List the objects with `GET /client/v4/accounts/<account>/r2/buckets/sweet-ime-alpha-feedback/objects?per_page=1000`. Follow `result_info.cursor` while `result_info.is_truncated` is true. Download each object from `.../objects/<key>` with the same bearer token.
- Save the export to `%LOCALAPPDATA%\SweetIME\alpha-feedback-export\` as `batches-<YYYYMMDD-HHMMSS>.jsonl` (one line per object with `key` and `uploaded` added) and `records-<YYYYMMDD-HHMMSS>.tsv` (`uploaded`, `version`, `policy`, `reading`, `text`, `original`). Never commit exports, because they hold users' text.
- `version` is the core loaded in the host app. Apps that started before an update keep sending with their old core until they restart.

## Releases

Release timing is a separate, manual decision. Only repository admins can create `v*` tags. Jobs that sign or publish run in the `release` environment, which only `main` and `v*` tags can use. It holds a copy of the Android keystore secrets. The checksum signing keys (P-384, ML-DSA-65 and legacy Ed25519) are `release` environment secrets; the public keys are repository variables because the build job embeds them without using the environment. The Cachix token and the Android keystore are repository secrets, so a workflow changed in a collaborator's branch can read them. Add only trusted collaborators. Use the patch version for bug fixes and the minor version for compatible new features during the `0.x` series. The release job refuses to publish unless `SWEET_IME_P384_PUBKEY`, `SWEET_IME_MLDSA_PUBKEY`, `SWEET_IME_MANIFEST_PUBKEY`, `SWEET_IME_P384_SIGNING_KEY`, `SWEET_IME_MLDSA_SIGNING_KEY` and `SWEET_IME_SIGNING_KEY` are set.

1. Bump the workspace version in `Cargo.toml`, the Sweet IME workspace entries in `Cargo.lock`, and the Nix package version in `nix/package.nix`. Merge a PR into `main` and confirm that `Release eligibility` passes for the release commit.
2. Create an annotated tag with `git tag -a vX.Y.Z <main-commit>` at the current tip of `main`. Put the title on the first line, then a blank line and Markdown bullets for the user-visible changes since the previous release. Name the platforms affected by platform-specific changes.
3. Push that tag to start the release workflow. Other PRs can merge into `main` while it runs. After it passes, verify that GitHub Releases shows the summary above the generated changelog and includes `SweetIME-Setup.exe`, `SweetIME-Android.apk`, `SHA256SUMS.p384`, `SHA256SUMS.mldsa` and the legacy `SHA256SUMS.sig`. For stable tags (without a hyphen), the workflow also requires `SWEET_IME_GPG_PRIVATE_KEY` (plus optional `SWEET_IME_GPG_PASSPHRASE` in the `release` environment and optional `SWEET_IME_GPG_FINGERPRINT` repository variable) to build GPG-signed APT and DNF repositories and deploy them to GitHub Pages via the `github-pages` environment (ensure `v*` tags are allowed in its deployment policy, and document the production GPG key fingerprint in `README.md` once provisioned).
4. Check the author and PR link for each changelog entry that came through a separate PR into `main`. Confirm the original author's GitHub login with `gh pr view <original-pr> --json author,url`. If the generated entry credits the maintainer who opened the follow-up PR, update it to mention the original contributor and link their PR. Save the updated notes with `gh release edit <tag> --notes-file <file>` and verify the published attribution.

Pre-releases follow the same PR, eligibility check and tagging steps on `main`. Use the pre-release version in the same files, for example `1.0.0-alpha.1`, and tag it as `v1.0.0-alpha.1`. GitHub publishes a tag with a hyphen as a pre-release and keeps the latest stable release marked as latest.
