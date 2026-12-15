# Sweet IME v2.0.0 prototype: follow-up priorities

This memo tracks follow-up items and accepted trade-offs for the
out-of-process sandboxed core (default standalone AppContainer build on Windows
via `scripts/build.ps1` — historically labeled `wai` in `core-mode.txt` — and
private `--stdio` `socketpair` on Linux and macOS). It complements
`docs/V2-PROTOTYPE.md`.

P0 items are release blockers for a WAI build that is distributed beyond the
test VM. P1 items are quality work. P2 items are roadmap work and are out of
scope for the Windows v2 prototype.

The target release after the P0 items is `v2.0.0-wai-prototype.1`, a
pre-release. See the release milestone section below.

## Priority summary

| Priority | Item | Area | Status |
|---|---|---|---|
| P0 | Chrome / Electron password fields | TSF input gate | Done (VM validated) |
| P0 | IPC hard timeout and broker liveness | core-ipc / broker | Done (VM validated) |
| P0 | AppContainer trust boundary | core-client / broker | Done (UWP re-test pending) |
| P0 | Multi-user uninstall and file replacement | installer | Done (multi-user test pending) |
| P1 | Cancellation for live conversion | core-ipc / core | Done (cooperative `Cancel { id }` over `--serve`, WAI broker, and Unix `--stdio`) |
| P1 | Persistent connection / multiplexing | core-ipc / client | Done on Linux/macOS (`--stdio` socketpair); Windows measure first |
| P2 | Remote core on fcitx5 / IBus and macOS (#306) | platform frontends | Implemented (private `--stdio` socketpair, Linux Landlock+seccomp TSYNC, macOS Seatbelt) |
| P2 | MSIX appSilo for the settings app | packaging | Optional |

## P0: release blockers

### 1. Chrome / Electron password fields

**Symptom.** In a Chromium password field, Sweet IME starts a composition and
shows candidates instead of passing keys through.

**Cause.** Chromium creates a separate TSF document per `TextInputType`. For
`TEXT_INPUT_TYPE_PASSWORD`, `TSFBridgeImpl::InitializeDisabledContext` sets
`GUID_COMPARTMENT_KEYBOARD_DISABLED` and `GUID_COMPARTMENT_EMPTYCONTEXT` on the
password document's context. The input-scope property and the Win32 edit style
are not reliable on the Chromium key path.

**Fix direction.**

- Read `GUID_COMPARTMENT_KEYBOARD_DISABLED` from the document that
  `ITfThreadMgr::GetFocus()->GetTop()` returns, not only from the context passed
  to a key callback. Chromium may deliver the key with the previous or a null
  context. `GUID_COMPARTMENT_EMPTYCONTEXT` is logged but is not a password
  signal by itself: empty Windows 11 UWP fields set it too.
- Advise `ITfCompartmentEventSink` on both compartments for the focused context,
  so a change hides an existing composition immediately; only
  keyboard-disabled changes the gate.
- Keep the UIA `IsPassword` check as a cached, off-thread fallback for hosts that
  do not expose context compartments. Never call UIA on the TSF thread.
- Reset the cache on focus and compartment changes.

**Acceptance.**

- Chrome and Electron password fields: typing produces dots and no composition,
  candidates, learning, or feedback.
- Chrome normal fields still convert and show candidates.
- Firefox and Win32 `ES_PASSWORD` / `EM_GETPASSWORDCHAR` fields do not regress.
- Private fields still convert without learning.
- Lock screen, sign-in, UAC, and secure desktops still pass keys through.

**Validation note.** A previous VM test may have run an old TSF DLL: after the
installer ran, `sweet_tsf_core-1.6.1.dll` still had the pre-install timestamp.
Check the installed file hash or timestamp before trusting a negative result.

**Status.** Implemented in the working tree and validated in the Windows 11 VM
on 2026-12-07. Chrome's normal field converted `konnnitiha`, and its password
field showed ten dots with no composition or candidate window. The test used a
new core file name (`sweet_tsf_core-test.dll`) because a same-version installer
cannot replace a loaded core with the same file name; the release version bump
provides the new name. Firefox was not retested in this run; the new path only
adds compartment checks, and the harness still covers password scopes.

### 2. IPC hard timeout and broker liveness

**Symptom.** A client that connects and stalls can hold the broker forever. A
stalled core can freeze the TSF key path.

**Cause.** The broker loop is single-threaded:

```text
accept() -> receive() -> core.request() -> respond()
```

`read_exact_timeout` only checks `CALL_TIMEOUT` when a read returns
`WouldBlock`; blocking pipe handles never do. The broker cannot accept another
connection while one client or one core call is stuck.

**Implemented.**

- `deadline_handle` cancels pending overlapped named-pipe I/O with `CancelIoEx`.
  `deadline_after` cancels synchronous anonymous-pipe I/O with
  `CancelSynchronousIo`.
- A client has `READ_TIMEOUT` (2 seconds) to send a request. One operation has
  `CALL_TIMEOUT` (5 seconds). The client cancels after 6 seconds.
- A timed-out broker core is killed and restarted. A timed-out client
  connection is dropped, and the broker accepts the next one.
- Tests cover a stalled client, a stalled response, and cancellation of an
  anonymous-pipe read. The VM log showed `os error 995` (operation aborted) for
  the stalled client.

**Acceptance.**

- A stalled client cannot delay another conversion by more than the timeout.
- The broker keeps accepting connections while one client is stalled.
- The TSF remains responsive when the core is slow, stopped, or killed.
- A timed-out core is restarted on the next request.

**Threat note.** The WAI pipe DACL grants `ALL APPLICATION PACKAGES`, so any
AppContainer that knows the per-user token can connect and stall the broker.
This is a local denial-of-service issue, not only an accidental-hang issue.

### 3. AppContainer trust boundary

**Symptom.** An AppContainer client cannot open the medium-IL broker process for
the image check. `RemoteConverter::connect` used to fall back to
`Client::connect_app_container`, which skips the image check, on any connect
error, including an image mismatch.

**Risk.**

- A same-user process that creates the pipe before the broker can impersonate
  it. A low-IL squatter is visible to the AppContainer client and should be
  rejected; a medium-IL squatter is not visible and remains a residual risk.
- The pipe DACL grants every AppContainer, and the broker does not authenticate
  the client. A malicious UWP app could send `Shutdown`, `Learn`, or
  `ApplyOptions`, or simply exhaust the broker.

**Implemented.**

- `check_server_image` returns a typed `ConnectError`: `ImageUnreadable` or
  `ImageMismatch`. The AppContainer fallback is used only for
  `ImageUnreadable`; a readable but mismatched image is rejected. Clients also
  always pin the expected `server` path to their installed binary instead of
  trusting `core-endpoint.json`, and connect with `SECURITY_SQOS_PRESENT |
  SECURITY_IDENTIFICATION` to prevent token impersonation.
- The WAI pipe DACL grants `ALL APPLICATION PACKAGES` only `0x0012019b` (client
  read/write without `FILE_CREATE_PIPE_INSTANCE`, `WRITE_DAC`, or `WRITE_OWNER`),
  blocking AppContainer pipe-instance hijacking (MITM).
- The broker finds the client PID with `Connection::peer_pid` and checks
  `TokenIsAppContainer`. It rejects `Shutdown`, `Learn`, `NoteTypedWord`,
  `ApplyOptions`, and `ReleaseMemory` from AppContainer clients, keeping UWP
  clients strictly read-only plus own-nonce `Cancel`, and caps AppContainer
  concurrent reader slots separately from desktop clients.
- `sweet-core-server` validates and clamps request text/context/array lengths
  and UTF-8 boundaries before running lattice search or neural reranking.
- The installer starts the broker after an update, not only at sign-in.
- Tests cover the image-mismatch error, live AppContainer pipe-hijack denial,
  the AppContainer request policy, and server input-limit validation.
  The UWP conversion re-test is pending because the test VM's input-method
  selection is currently stuck on Microsoft IME.

**Acceptance.**

- A low-IL process that squats the pipe cannot impersonate the broker.
- A malicious AppContainer cannot stop the core or poison learning.
- The residual risk for a medium-IL same-user squatter is documented.

**Decision point.** If UWP support is not required for a build, remove the
`ALL APPLICATION PACKAGES` grant instead of carrying this boundary.

### 4. Multi-user uninstall and file replacement

**Symptom.** The uninstaller stops only the core of the user running it. Another
signed-in user keeps a broker and core running, with DLLs and the dictionary
mapped, until that user signs out.

**Implemented.**

- The current user still gets a graceful `sweet-core-server.exe --shutdown`, so
  pending history is flushed.
- The elevated installer then runs `taskkill /F /IM sweet-core-broker.exe` and
  `taskkill /F /IM sweet-core-server.exe` to reach cores in other sessions.
  This is a force stop; their pending history is not flushed.
- After an update, the unelevated setup parent starts the new core so the WAI
  broker is running immediately instead of only at the next sign-in.
- A fully graceful multi-user stop with `WTSEnumerateSessions`,
  `WTSQueryUserToken` and `CreateProcessAsUser` remains future work.

**Acceptance.**

- Install, update, and uninstall succeed with more than one user signed in.
- No orphaned broker or core remains after uninstall.
- No file-in-use error when replacing the TSF DLLs or the dictionary.
- The current user's graceful shutdown runs so pending history writes are
  flushed; other users are force-stopped.

## P1: quality work

### 5. Cancellation for live conversion

**Symptom.** `ConverterApi::convert_best_while` can stop early in-process, but
`RemoteConverter` previously ignored the `still_needed` callback and the
thread-local cancellation flag. A stale live conversion ran to completion on
the core.

**Implemented.**

- Added optional `cancel_id: Option<u64>` (random 64-bit nonce from
  `getrandom`) to `Request::ConvertBest` and a new `Request::Cancel { id }`.
- `sweet-core-server` separates reading/accepting from the conversion worker
  thread in both `--serve` and `--stdio` modes, holding a `CancelRegistry`
  (including a bounded early-cancel buffer) that drives
  `sweet_engine::cancel::with_flag` inside `convert_best_while`.
- On `--stdio` (Windows WAI AppContainer and Linux/macOS private `socketpair`),
  `Request::Cancel { id }` is a one-way notification so `stdout` responses stay
  strictly 1:1 with non-cancel requests while cancellation runs out-of-band.
- `sweet-core-broker` accepts `Request::Cancel { id }` on its accept thread and
  forwards it directly to the AppContainer's `stdin` without waiting behind an
  in-flight `stdout` read. Random 64-bit IDs keep `Cancel` safe to permit for
  AppContainer (UWP) clients.
- `RemoteConverter::convert_best_while` arms a reusable `CancelWatcher` on the
  thread-local `sweet_engine::cancel::current()` flag (woken via `Condvar` in
  `sweet_engine::cancel::signal`) and sends `Request::Cancel { id }` as soon as
  a newer keystroke supersedes the live job.
- `crates/fcitx5` (fcitx5 / IBus) and `crates/macos` now pass per-context IDs
  to `LiveConversionWorker::submit_for_window` so Linux and macOS also cancel
  obsolete live conversions.

### 6. Persistent connection / multiplexing

**Symptom.** Every call opens a pipe connection, writes one frame, reads one
frame, and closes it. This is simple but adds connect and JSON overhead to every
keystroke.

**Fix direction.**

- Use a persistent connection with request IDs, or a small connection pool.
- Handle reconnect, core version changes, timeouts, and head-of-line blocking.
- Measure first. If p95 conversion latency is already acceptable, keep the
  one-shot design and document the choice.

**Acceptance.** A measured latency improvement, with no regression in timeout,
restart, or version-upgrade behavior.

## P2: roadmap

### 7. Remote core on fcitx5 / IBus, macOS, and Android (#306)

Implemented on `v2.0.0-prototype` for Linux and macOS:

- fcitx5 / IBus: `crates/fcitx5` (shared by both frontends) spawns a private
  `sweet-core-server --stdio` over an unnamed `AF_UNIX` `socketpair` via
  `RemoteConverter::with_stdio_server`; `sweet-core-server` applies
  `RLIMIT_CORE = 0`, `PR_SET_DUMPABLE(0)`, `PR_SET_NO_NEW_PRIVS`, Landlock LSM,
  and thread-synced seccomp-BPF (`SECCOMP_FILTER_FLAG_TSYNC`, denying all
  sockets including `AF_UNIX`) before parsing dictionaries or models. Packaged
  in `nix/package.nix` and `scripts/package-linux.sh`.
- macOS: `crates/macos` spawns bundled
  `Sweet IME.app/Contents/MacOS/sweet-core-server --stdio` over a private
  `socketpair`; the server sets `RLIMIT_CORE = 0` and applies a deny-default
  Seatbelt profile (`sandbox_init`) with zero `network-*` rules before loading
  dictionaries or models. Bundled and signed in `macos/build.sh`.
- Android: the IME app already runs in its own OS UID sandbox, so a separate
  Binder parser process remains optional / out of scope for now.

### 8. MSIX appSilo for the settings app

The TSF is an in-process COM DLL loaded into other applications. It cannot be
packaged as an appSilo app. The meaningful boundary is the parser core, which
the WAI build already isolates in an AppContainer.

Packaging the settings app as appSilo is possible but optional. It does not
improve the IME's password or dictionary isolation.

## Accepted limitations

- The TSF itself cannot run in an appSilo package; it must load in the host
  application.
- Full desktop-parity server verification for AppContainer clients needs a
  privileged or attested component. The prototype accepts a weaker boundary and
  documents it.
- Android stays in-process inside the Android app sandbox; Windows, Linux
  (fcitx5 / IBus), and macOS use the out-of-process sandboxed core.
- `config_dir` remains read-write for atomic `history.tsv` renames (moving
  `history.tsv` to a dedicated subdirectory is future work); `data_dir` itself
  is read-only in `--stdio` mode with RW narrowed to `zenz_cache_dir` and
  `core-server.log`.
- Integrity sidecars (`.sha256`) verify present hashes and keep legacy
  pre-upgrade files readable unless `SWEET_IME_REQUIRE_SIDECAR=1` is set.
- Authenticode signing (M-1) is still required for distribution and Windows app
  testing on other machines.

## Release milestone: v2.0.0-wai-prototype.1

Cut this pre-release after all P0 items are complete. P1 and P2 can remain
documented limitations.

`2.0.0-wai-prototype.1` is valid SemVer. The settings updater's
`compare_versions` orders it after `2.0.0-alpha.*` and before `2.0.0`.
`Channel::of` classifies it as Beta because the pre-release does not start with
`alpha`. The WAI asset is `SweetIME-Setup-WAI.exe`, not the updater's
`SweetIME-Setup.exe`, so `release_from` will not attach it as an automatic
update. Decide whether that is desired before publishing; use a draft release
or a dedicated channel if the prototype should not appear in the Beta or Alpha
lists at all.

- Bump the workspace version in `Cargo.toml`, the Sweet IME entries in
  `Cargo.lock`, and `nix/package.nix` to `2.0.0-wai-prototype.1`.
- Rebuild both installers. `scripts/build.ps1` names the TSF core
  `sweet_tsf_core-2.0.0-wai-prototype.1-<hash>.dll`, where `<hash>` is the
  first 12 hex digits of the DLL's SHA-256 (different for x64 and x86), and
  writes that name to `core.txt`; confirm both the x64 and x86 values.
- Update `docs/V2-PROTOTYPE.md` and this memo with the final status.
- Run the validation checklist below on a clean VM.
- Tag `v2.0.0-wai-prototype.1` and publish it as a pre-release. The build is
  unsigned; keep the Authenticode M-1 note in the release text.

## Validation checklist

- `cargo test --locked --workspace --all-targets -- --test-threads=1`
- `cargo build --locked --release -p sweet-tsf` for x64 and
  `i686-pc-windows-msvc`.
- Build both installers and run `--verify`.
- Clean VM install, then confirm the installed TSF DLL timestamp or hash.
- Chrome normal field, Chrome password field, Firefox password field.
- UWP Settings search field.
- Lock screen, sign-in, and UAC.
- Two-user install, update, and uninstall.
- IPC stress: stalled client, slow core, killed broker, timed-out request.

## Validation log

### 2026-12-07: Chrome / Electron password fields

- The WAI test build was installed in the Windows 11 VM.
- Chrome normal field: `konnnitiha` produced a composition and candidates.
- Chrome password field: ten dots, no composition, no candidate window.
- The first attempt still loaded the old core because `core.txt` named the old
  `sweet_tsf_core-1.6.1.dll`. A test core with a new file name
  (`sweet_tsf_core-test.dll`) was installed beside it and selected through
  `core.txt`; that is the path the version bump will use in the release.
- `cargo test --locked --workspace --all-targets -- --test-threads=1` passes
  after the `sweet-core-ipc` round-trip test uses a test-only pipe token. The
  production token collides with a live installed core on a developer machine.

### 2026-12-07: IPC timeouts and broker liveness

- A PowerShell named-pipe client connected to the running WAI broker and sent
  nothing. Chrome still converted while the client was connected.
- `%LOCALAPPDATA%\SweetIME\core-broker.log` showed
  `WAI client read: ... (os error 995)` (operation aborted), confirming the
  read deadline dropped the stalled connection.
- The core idled for more than 12 seconds and then converted normally; the
  stdio read in the AppContainer core has no idle deadline.
- Unit tests cover a stalled client, a stalled response, and cancellation of an
  anonymous-pipe read.

### 2026-12-07: installer lifecycle

- A WAI update on the VM stopped the old broker/core and installed
  `sweet_tsf_core-p0-test3.dll`; the unelevated setup parent started the new
  broker and AppContainer core immediately.
- `core.txt` named the new core and the broker/core processes were running in
  the same session after the update.
- Multi-user uninstall was not exercised with two signed-in users.

### 2026-12-07: UWP follow-up

- Treating `GUID_COMPARTMENT_EMPTYCONTEXT` alone as a password was a
  regression: Windows 11 UWP fields set it while empty. Only
  `GUID_COMPARTMENT_KEYBOARD_DISABLED` is the password signal now.
- The Settings search box accepts ASCII again after the fix.
- The VM's input-method selection stayed on Microsoft IME even after the
  language list was reduced to Sweet IME and the profile was confirmed enabled.
  A UWP conversion re-test is still needed on a clean VM or a normal
  language-switcher hotkey.

### 2026-12-07: v2.0.0-wai-prototype.1 release candidate

- Built both installers. The TSF core is
  `sweet_tsf_core-2.0.0-wai-prototype.1.dll`.
- WAI update on the VM: the old broker/core stopped, the versioned core was
  installed, and the unelevated setup parent started a new broker and
  AppContainer core.
- Chrome: normal field converted `konnnitiha`, password field showed ten dots
  with no candidates, and conversion still worked after twelve seconds idle.
- UWP is still blocked by the VM's input-method selection: Settings uses
  Microsoft IME even though the Sweet IME profile is enabled and the language
  list contains only Sweet IME. This is a VM/input-profile issue to retest on a
  clean VM, not a TSF build failure.

## References

- `crates/core-ipc/src/lib.rs`: frame limits, `CALL_TIMEOUT`,
  `connect_app_container`.
- `crates/core-ipc/src/peer.rs`: pipe DACL, `check_server_image`.
- `crates/core-broker/src/main.rs`: broker loop, AppContainer spawn, job object.
- `crates/core-client/src/lib.rs`: fallback, version restart, spawn policy.
- `crates/tsf/src/service.rs`: key gate, focus tracking, compartment sinks.
- `crates/installer/src/ops.rs`: Run key, `stop_core`, AppContainer ACL.
- `crates/installer/src/workflow.rs`: update and uninstall flow.
- `docs/V2-PROTOTYPE.md`: architecture and current behavior.
