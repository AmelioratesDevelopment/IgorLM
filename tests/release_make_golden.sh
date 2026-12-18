#!/usr/bin/env bash
# Task 0.3 of feature_release_updates: make the minisign golden vectors with the REAL minisign CLI.
#
#   tests/release_make_golden.sh       needs `minisign` (Ubuntu: sudo apt install minisign)
#
# It makes a TEST-ONLY keypair with no passphrase in a temporary directory, signs the two fixture
# files in tests/fixtures/release/minisign/ (one with a non-ASCII trusted comment), verifies both
# with `minisign -V -H` (prehashed ED only), copies the public key next to them as
# TEST_ONLY_minisign.pub and DELETES the secret key. It never touches a production key: it never
# reads ~/.minisign or any other existing key file.
#
# Afterwards commit the public key and the two .minisig files (tests/fixtures/release/minisign/).
set -euo pipefail
command -v minisign >/dev/null || { echo "minisign is not installed (Ubuntu: sudo apt install minisign)"; exit 2; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
D="$ROOT/tests/fixtures/release/minisign"
for f in golden-ascii.txt golden-utf8.json; do
    [ -f "$D/$f" ] || { echo "missing fixture $D/$f"; exit 2; }
done
KEYDIR=$(mktemp -d "${TMPDIR:-/tmp}/minisign-test-key.XXXXXX")
trap 'rm -rf "$KEYDIR"' EXIT
echo "minisign: $(minisign -v 2>&1 | head -1)"

minisign -G -W -f -p "$KEYDIR/test.pub" -s "$KEYDIR/test.key" \
    -c "TEST ONLY key for IgorLM golden vectors - never a release key" >/dev/null
minisign -S -s "$KEYDIR/test.key" -m "$D/golden-ascii.txt" -x "$D/golden-ascii.txt.minisig" \
    -c "TEST ONLY signature" -t "golden vector 1: ascii trusted comment"
minisign -S -s "$KEYDIR/test.key" -m "$D/golden-utf8.json" -x "$D/golden-utf8.json.minisig" \
    -c "TEST ONLY signature" -t "golden vector 2: Grüße, naïve café, 日本語, ✓"
cp "$KEYDIR/test.pub" "$D/TEST_ONLY_minisign.pub"

for f in golden-ascii.txt golden-utf8.json; do
    minisign -V -H -p "$D/TEST_ONLY_minisign.pub" -m "$D/$f" -x "$D/$f.minisig"
    alg=$(sed -n 2p "$D/$f.minisig" | python3 -c 'import base64,sys; print(base64.b64decode(sys.stdin.read().strip())[:2].decode())')
    echo "  $f.minisig algorithm: $alg (ED = BLAKE2b-512 prehashed, the only one the client accepts)"
done
echo
echo "Done; the secret key is deleted. Commit these:"
( cd "$ROOT" && git status --short tests/fixtures/release/minisign/ )
