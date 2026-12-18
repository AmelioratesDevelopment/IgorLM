# Trusted release keys

Every `*.pub` file here is a minisign-format public key this tree trusts to sign release
manifests (`igorlm/release/verify.py` reads them as one keyring and picks the key by the key id
in the signature). A manifest signed by any of them verifies; a manifest signed by a key not
listed here is refused, naming its key id.

- The release key and the second, escrowed key are made by the maintainer alone; only their
  public halves are added here, in a commit that is then released.
- Rotation: a release adds the next key before it is used; a key is removed only in a later
  release.
- Never put the test-only key from `tests/fixtures/release/minisign/` here.

The trusted keys today:

| Key id | File | Use |
|--------|------|-----|
| `20FD2C8990DA7052` | `20FD2C8990DA7052.pub` | the release signing key |
| `DBD1E76DC6288696` | `DBD1E76DC6288696.pub` | the escrowed backup key, kept offline |

## Making the keys (maintainer, no `minisign` needed)

Signing is pure Python, so no maintainer needs the `minisign` program:
`tools/release/release.py` uses `cryptography`, which the venv already has. Run from the
repository root, with the secret key going to removable media, never into the repository
(keygen refuses a secret key path inside `--repo`):

    <venv>/bin/python -m tools.release.release keygen --secret-key /media/<usb>/igorlm-release.key

It asks for a passphrase twice (it must be non-empty and match), writes the encrypted secret key
with mode 0600 (POSIX only: Windows and FAT-formatted USB sticks ignore it; the encryption is the
protection), writes the public key here as `<KEYID>.pub`, and prints the key id. It never
overwrites an existing key file. Run it **a second time**, onto a different medium kept somewhere
else, to make the escrowed backup key; commit both `.pub` files.

The secret key file is IgorLM's own format (documented in `tools/release/signing.py`): JSON
holding the key id, the public key, and the Ed25519 private key as an encrypted PKCS#8 PEM whose
password is the passphrase stretched with scrypt (n=2^20, r=8, p=1, salted with a random salt
and the key id). Losing the passphrase loses the key; there is no recovery other than the
escrowed key.

## Signing and checking a release

    <venv>/bin/python -m tools.release.release sign   --manifest dist/manifest.json \
                                                      --secret-key /media/<usb>/igorlm-release.key
    <venv>/bin/python -m tools.release.release verify --tag v0.9.0 --manifest dist/manifest.json \
                                                      --archive dist/igorlm-0.9.0.zip

`sign` asks for the passphrase once and writes `dist/manifest.json.minisig`; it refuses to replace
an existing signature unless `--overwrite` is given. `verify` checks it with the keyring of the
tag, so this directory at the tag must already hold the signing key's `.pub`.

The signature and public key files are minisign's own `ED` formats, so anyone (an IT team, for
example) can still check a release by hand with the real minisign CLI:

    minisign -Vm manifest.json -P <the base64 line of a .pub file here>
