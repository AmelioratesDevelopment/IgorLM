# installer-pins golden files

Five outputs of `python3 -m igorlm.catalog installer-pins`, compared byte for byte by
`tests/test_tier_installer.py`. They were committed on 2026-12-17 so that the two tests run
in any clone, with or without the project's history. Each file is `KEY=value` lines and
depends on nothing of the machine it was made on.

| File | Bytes | What it is | Test |
|------|-------|------------|------|
| `installer_pins_default.txt` | 857 | `installer-pins` with no machine argument and the shipped catalog, as release 0.9.6 printed it, before the machine argument existed | `t22_no_machine_argument_is_byte_identical_to_0_9_6` |
| `installer_pins_vram_2048.txt` | 1,041 | `installer-pins --vram-mib 2048` with the test's fixture catalog, as printed before `card_pins` picked the chat entry once (RT-I3) | `rt_i3_card_pins_output_is_byte_identical_to_before` |
| `installer_pins_vram_8192.txt` | 951 | the same for `--vram-mib 8192` | the same |
| `installer_pins_vram_12288.txt` | 956 | the same for `--vram-mib 12288` | the same |
| `installer_pins_vram_16384.txt` | 956 | the same for `--vram-mib 16384` | the same |

The fixture catalog is the one `tier_catalog()` builds in the test file.

## When a file may change

Only on purpose. A deliberate change of the shipped default pins (the first file) or of the
test's fixture catalog (the other four) is a reviewed regeneration from today's code: run the
command above with the same arguments and the same catalog, replace the file, update the byte
count here, and say in the commit which pin changed and why. A difference nobody intended is
the regression these files exist to catch.
