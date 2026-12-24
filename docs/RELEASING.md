# Releasing (maintainer runbook)

How a public release is made. Releases are published as GitHub Releases of
[https://github.com/AmelioratesDevelopment/IgorLM](https://github.com/AmelioratesDevelopment/IgorLM):
one signed zip, its manifest and the manifest's signature. Clients check the releases
anonymously and trust only the keys in [`igorlm/release/keys/`](../igorlm/release/keys/README.md).

The public repository is not where development happens. The maintainer develops in a private
repository; each release tag there is exported as **one commit and one annotated tag** of the
public repository by `tools/release/export_public.py`, which takes only the paths
`tools/release/public.txt` allows, byte for byte, and refuses anything its scan
(`tools/release/scrub.py`) or its checks find. Nothing in this runbook pushes or publishes by
itself: every push and every GitHub write is a command the maintainer runs by hand.

In the commands below, `<venv>` is the private checkout's venv, `vX.Y.Z` the release tag and
`~/IgorLM-public` the local clone of the public repository.

## Once

1. Create the two release keys (`release.py keygen`, see `igorlm/release/keys/README.md`) and
   release their `.pub` files before the first signed release.
2. Fill in `tools/release/public.json` in the private repository: `author_name`, and
   `author_email` with your GitHub noreply address (GitHub > Settings > Emails,
   `<id>+<username>@users.noreply.github.com`). The export refuses while it holds the
   placeholder.
3. On GitHub, create the empty public repository (no README, no licence, no .gitignore). In its
   settings, enable **private vulnerability reporting** (SECURITY.md sends reports there) and
   **immutable releases** (a published release's assets can then never be replaced).
4. Make the local public clone: `git init -b main ~/IgorLM-public`, and log `gh` in once:
   `gh auth login`.

## Each release

1. **Tag** the release in the private repository: `igorlm/VERSION` says `X.Y.Z`, the work tree
   is clean, `git tag -a vX.Y.Z -m "IgorLM X.Y.Z"`.
2. **Dry run of the export**, and read what it lists (files per top-level directory, binary
   files, excluded paths, what would be refused):

   ```bash
   python3 tools/release/export_public.py --private . --tag vX.Y.Z \
       --public ~/IgorLM-public --dry-run
   ```

   A surprise is fixed in the private repository (an exclude in `public.txt`, a rule in the
   private denylist, a file changed), never by editing the public clone. Then tag again.
3. **Export** (the commit message is the release notes file, or `<repo name> X.Y.Z`):

   ```bash
   python3 tools/release/export_public.py --private . --tag vX.Y.Z \
       --public ~/IgorLM-public --message-file notes-X.Y.Z.md
   ```

4. **Push** what the export printed: `git -C ~/IgorLM-public push origin main vX.Y.Z` (the
   first time, add the remote first: `git -C ~/IgorLM-public remote add origin
   https://github.com/AmelioratesDevelopment/IgorLM.git`).
5. **Build** from the public clone, so the zip's commit is a public one. The default release
   config (`tools/release/release.json`) is the public `stable` channel on GitHub; a public
   build never embeds a token (build refuses `--embed-token-file` for it):

   ```bash
   <venv>/bin/python -m tools.release.release build --repo ~/IgorLM-public --tag vX.Y.Z \
       --out dist/vX.Y.Z --notes-file notes-X.Y.Z.md
   ```

6. **Sign** with the release key, then **verify** against the keyring at the tag:

   ```bash
   <venv>/bin/python -m tools.release.release sign --manifest dist/vX.Y.Z/manifest.json \
       --secret-key /media/<usb>/igorlm-release.key
   <venv>/bin/python -m tools.release.release verify --repo ~/IgorLM-public --tag vX.Y.Z \
       --manifest dist/vX.Y.Z/manifest.json --archive dist/vX.Y.Z/igorlm-X.Y.Z.zip
   ```

7. **check-public**: the zip carries no channel token, its `RELEASE.json` names the `github`
   source, nothing in it trips the scan (pass the private denylist with `--denylist` when you
   keep one), and the signature verifies with the tag's keyring:

   ```bash
   <venv>/bin/python -m tools.release.release check-public dist/vX.Y.Z/igorlm-X.Y.Z.zip \
       --repo ~/IgorLM-public --manifest dist/vX.Y.Z/manifest.json \
       --denylist tools/release/public-denylist.txt
   ```

8. **publish-github** repeats those checks, verifies with the public clone's trusted keys, and
   **prints** the commands that publish the release. It runs none of them and never talks to
   GitHub:

   ```bash
   <venv>/bin/python -m tools.release.release publish-github --repo ~/IgorLM-public \
       --tag vX.Y.Z --dist dist/vX.Y.Z --denylist tools/release/public-denylist.txt
   ```

   Run what it prints, in order: two `cp` lines that give the manifest and its signature the
   names clients read (`manifest.stable.json`, `manifest.stable.json.minisig`); `gh release
   create vX.Y.Z --draft --verify-tag ...` with the three assets (a draft is invisible to
   clients, so nobody sees a release with an asset missing); then look at the draft on GitHub
   (three assets, the notes) and publish it with `gh release edit vX.Y.Z --draft=false ...`.
9. **Check from a client**: on a release install, `igorlmctl update --dry-run` names the new
   version. After the second public release, check a full update on a fresh account: download
   the previous zip, `./install.sh --skip-models`, `igorlmctl update`.

## One zip, two systems

The same signed zip installs on Linux and on Windows: there is no Windows build. What makes
that true is checked before the tag, not after:

- **The tests.** Every suite runs on Ubuntu and on Windows, on Python 3.11 and 3.13, for every
  push (`.github/workflows/tests.yml`; `./run-tests.sh` and `run-tests.cmd` run the same
  runner locally). Tag only a commit whose four jobs are green. The Windows jobs also run a
  real update and rollback of a release install, offline (`tests/it_release_windows.py`).
- **What the hosted machines cannot check**: they have no GPU and no LM Studio. Before a
  release that changes how models are loaded or measured, run `igorlmctl bench --quick` on a
  real machine of each system.
- **Step 9 on Windows** is the same check with that system's launcher: on a release install
  there, `igorlmctl update --dry-run`; on a fresh account, `install.cmd --skip-models`, then
  `igorlmctl update`.
- **Line endings.** `.gitattributes` keeps every file LF except `*.cmd` and `*.bat`, and the
  archive step runs git with `core.autocrlf=false`, so a zip built on Windows is byte for
  byte the zip built on Linux.
- **The Claude Code plugin.** A cached plugin copy changes only when `claude-plugin`'s
  `plugin.json` version changes: bump it in any release that changes `hooks.json`.

## Moving an existing install to the public releases

A release install made from another channel switches with one command, and from then on sends
no token anywhere (a `github` channel is anonymous):

```bash
igorlmctl release config --channel stable --source github \
    --url https://github.com/AmelioratesDevelopment/IgorLM
igorlmctl release status        # token: not used (public channel)
igorlmctl update --dry-run      # answers from GitHub
```

A git checkout moves with `igorlmctl migrate --to-release --channel stable --source github
--url https://github.com/AmelioratesDevelopment/IgorLM`.

## Self-hosted private channels

The release tool also serves a self-hosted Forgejo or Gitea releases repository with a read-only
download token (`build --embed-token-file`, `publish`). Such builds name their own release
config with `--config` (for `build`, and for `publish`, which takes the releases repository from
that config's `channel_url`, or from `--repo-url`). `release.py --help` and its module docstring
describe every option.
