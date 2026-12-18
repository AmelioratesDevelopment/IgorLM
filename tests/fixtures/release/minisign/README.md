# minisign golden vectors: TEST ONLY

feature_release_updates Task 0.3. These files pin `igorlm/release/verify.py` to the real
`minisign` CLI (Design Risk Register row 1.4).

- `TEST_ONLY_minisign.pub`: the public half of a **test-only** keypair made with
  `minisign -G -W` (no passphrase). Its secret key was deleted right after signing and was never
  committed. It is **never** in `igorlm/release/keys/`, and no release is ever signed with it.
- `golden-ascii.txt` + `.minisig`: an ASCII trusted comment.
- `golden-utf8.json` + `.minisig`: a non-ASCII (UTF-8) trusted comment.

Regenerate with `tests/release_make_golden.sh` (it needs the `minisign` CLI). The bytes of every
file here are signed, so git must not touch their line endings (`.gitattributes`).
