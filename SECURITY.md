# Security policy

## Reporting a vulnerability

Please report a vulnerability **privately**, through GitHub's private vulnerability reporting:
[https://github.com/AmelioratesDevelopment/IgorLM/security/advisories/new](https://github.com/AmelioratesDevelopment/IgorLM/security/advisories/new)
(the repository's **Security** tab, then **Report a vulnerability**). Do not open a public
issue or pull request for it.

Say what is affected (version, file or command), how to reproduce it and what an attacker gains.
You will get an answer as soon as the maintainer can look at it; this is a one-person project,
so please allow a few days. A fix ships in the next release, and the advisory is published once
that release is out. Credit is given unless you ask otherwise.

## Supported versions

Only the **latest release** on the
[releases page](https://github.com/AmelioratesDevelopment/IgorLM/releases) gets fixes. Update
with `igorlmctl update` (a release install) or `git pull` and `./install.sh` (a git checkout).

## What a release signature protects

Every release carries `manifest.stable.json`, signed with minisign's Ed25519 format
(`manifest.stable.json.minisig`). The manifest holds the release zip's sha256 and size.
`igorlmctl update` refuses a manifest that is not signed by a key built into the running
install, and an archive whose sha256 or size differs from the signed manifest's, before anything
is unpacked; a release whose new version does not start is rolled back by itself.

The trusted public keys are in [`igorlm/release/keys/`](igorlm/release/keys/README.md):

| Key id | Use |
|--------|-----|
| `20FD2C8990DA7052` | the release signing key |
| `DBD1E76DC6288696` | the escrowed backup key (kept offline; used if the first is lost) |

To check a release by hand:
`minisign -Vm manifest.stable.json -P <the base64 line of one of those .pub files>`.

A signature proves that the maintainer published that zip; it does not make the code inside it
safe to run on your machine. IgorLM runs as your user, reads the files and runs the commands
your Claude Code session gives it, and talks only to the model servers you configure
(`~/.config/igorlm/backends.toml`). By default its HTTP endpoints listen on the loopback interface only.

## Out of scope

- The model servers IgorLM talks to (LM Studio, and the llama.cpp `llama-server` from LM
  Studio's own runtime that IgorLM starts for vision on the CPU) and the models themselves.
- Claude Code and its own permission system.
- A setup where you have exposed IgorLM's loopback ports to a network yourself.
