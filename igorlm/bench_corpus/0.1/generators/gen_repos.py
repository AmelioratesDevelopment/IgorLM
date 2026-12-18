"""The two synthetic repositories of corpus 0.1 and the commit patches.

  * repos/shop: a tiny cart-and-tax project; patches/pNN.diff are git-style unified diffs
    against it (difflib output with git headers, so `git apply` takes them). The runner
    copies the base into a throwaway git repo, applies one patch and stages it for
    commit_message.
  * repos/relay: a small Python package with a KNOWN call graph for clew_digest and
    clew_explore. Function names are drawn per seed from synonym pools, so a new major
    version renames them; the edges are fixed and are the ground truth.
"""
import difflib

SHOP = {
    "pyproject.toml": '[project]\nname = "shop"\nversion = "0.4.1"\n',
    "README.md": "# shop\n\nA tiny cart and tax library.\n\n## Usage\n\n    from shop.cart import "
                 "Cart\n",
    "docs/usage.md": "# Usage\n\nCreate a Cart for a region, add items, read the total.\n",
    "src/shop/__init__.py": '__version__ = "0.4.1"\n',
    "src/shop/cart.py": '''"""A shopping cart."""
from .tax import tax_for


def _fmt(cents):
    return f"{cents / 100:.2f}"


class Cart:
    def __init__(self, region):
        self.region = region
        self.items = {}

    def add_item(self, sku, qty, price_cents):
        held = self.items.get(sku, (0, price_cents))[0]
        self.items[sku] = (held + qty, price_cents)

    def total_cents(self):
        net = sum(q * p for q, p in self.items.values())
        return net + tax_for(self.region, net)

    def receipt(self):
        lines = [f"{sku} x{q} {_fmt(p)}" for sku, (q, p) in sorted(self.items.items())]
        lines.append(f"total {_fmt(self.total_cents())}")
        return "\\n".join(lines)
''',
    "src/shop/tax.py": '''"""Sales tax per region."""
TAX_RATES = {"south": 0.07, "east": 0.05}


def tax_for(region, net_cents):
    return int(net_cents * TAX_RATES.get(region, 0.0))
''',
    "src/shop/inventory.py": '''"""Stock lookups."""


def stock_level(db, sku):
    return db.query("select qty from stock where sku = ?", sku)


def restock_window(days):
    return list(range(1, days))
''',
    "tests/test_cart.py": '''from shop.cart import Cart


def test_total_adds_tax():
    c = Cart("south")
    c.add_item("A1", 2, 500)
    assert c.total_cents() == 1070
''',
}


def _sub(path, old, new):
    text = SHOP[path]
    assert old in text, (path, old)
    return text.replace(old, new)


# (patch name, {path: new text}, expected types, identifiers, reference message)
PATCHES = (
    ("p01", {"src/shop/cart.py": _sub("src/shop/cart.py", "    def add_item(self, sku, qty, price_cents):\n",
                                      "    def add_item(self, sku, qty, price_cents):\n"
                                      "        if qty <= 0:\n"
                                      "            raise ValueError(\"qty must be positive\")\n"),
             "tests/test_cart.py": SHOP["tests/test_cart.py"] + '''

def test_add_item_rejects_zero_and_negative():
    import pytest
    c = Cart("south")
    with pytest.raises(ValueError):
        c.add_item("A1", 0, 500)
'''},
     ["fix"], ["add_item"], "fix(cart): reject non-positive quantities in add_item"),
    ("p02", {"src/shop/tax.py": _sub("src/shop/tax.py", '"east": 0.05}', '"east": 0.05, "north": 0.06}')},
     ["feat"], ["north"], "feat(tax): add a 6% rate for the north region"),
    ("p03", {"README.md": SHOP["README.md"] + "    cart = Cart(\"south\")\n    cart.add_item(\"A1\", 2, "
                                              "500)\n    print(cart.receipt())\n",
             "docs/usage.md": SHOP["docs/usage.md"] + "\nTotals include the region's sales tax.\n"},
     ["docs"], [], "docs: show a receipt example and explain that totals include tax"),
    ("p04", {"src/shop/cart.py": SHOP["src/shop/cart.py"].replace("_fmt", "format_price")},
     ["refactor"], ["format_price"], "refactor(cart): rename _fmt to format_price"),
    ("p05", {"tests/test_tax.py": '''from shop.tax import tax_for


def test_tax_rounds_down():
    assert tax_for("south", 999) == 69


def test_unknown_region_has_no_tax():
    assert tax_for("nowhere", 1000) == 0
'''},
     ["test"], [], "test(tax): cover rounding and unknown regions"),
    ("p06", {"src/shop/inventory.py": _sub("src/shop/inventory.py", '''def stock_level(db, sku):
    return db.query("select qty from stock where sku = ?", sku)''', '''_CACHE = {}


def stock_level(db, sku):
    if sku not in _CACHE:
        _CACHE[sku] = db.query("select qty from stock where sku = ?", sku)
    return _CACHE[sku]''')},
     ["perf", "refactor", "feat"], ["stock_level"], "perf(inventory): cache stock_level lookups"),
    ("p07", {"pyproject.toml": SHOP["pyproject.toml"].replace("0.4.1", "0.4.2"),
             "src/shop/__init__.py": SHOP["src/shop/__init__.py"].replace("0.4.1", "0.4.2")},
     ["chore", "build"], [], "chore: bump the version to 0.4.2"),
    ("p08", {"src/shop/inventory.py": _sub("src/shop/inventory.py", "range(1, days)",
                                           "range(1, days + 1)")},
     ["fix"], ["restock_window"], "fix(inventory): include the last day in restock_window"),
)


def git_diff(changes):
    """A git-style unified diff of `changes` ({path: new text}) against SHOP."""
    out = []
    for path in sorted(changes):
        old = SHOP.get(path)
        out.append(f"diff --git a/{path} b/{path}\n")
        if old is None:
            out.append("new file mode 100644\n")
        out += difflib.unified_diff((old or "").splitlines(True), changes[path].splitlines(True),
                                    "/dev/null" if old is None else f"a/{path}", f"b/{path}")
    return "".join(out)


# role -> synonym pool; edges are role -> callees, in call order.
ROLES = {
    "main": ["main"], "parse_args": ["parse_args", "read_flags"],
    "serve": ["serve", "serve_forever", "run_server"],
    "accept": ["accept_conn", "accept_client"], "report_stats": ["report_stats", "log_stats"],
    "dispatch": ["dispatch", "route_request"], "handle_get": ["handle_get", "on_get"],
    "handle_put": ["handle_put", "on_put"], "handle_delete": ["handle_delete", "on_delete"],
    "read_record": ["read_record", "load_record"], "write_record": ["write_record", "store_record"],
    "delete_record": ["delete_record", "drop_record"], "lock": ["acquire_lock", "take_lock"],
    "checksum": ["checksum", "crc_of"], "encode": ["encode_body", "pack_body"],
    "decode": ["decode_body", "unpack_body"], "write_audit": ["write_audit", "append_audit"],
    "rotate": ["rotate_audit", "roll_audit"], "audit_legacy": ["audit_legacy", "old_audit"],
}
EDGES = {
    "main": ["parse_args", "serve"], "serve": ["accept", "dispatch", "report_stats"],
    "dispatch": ["handle_get", "handle_put", "handle_delete"],
    "handle_get": ["read_record", "decode"], "handle_put": ["encode", "write_record", "write_audit"],
    "handle_delete": ["delete_record", "write_audit"], "read_record": ["lock", "checksum"],
    "write_record": ["lock", "checksum"], "delete_record": ["lock"],
    "write_audit": ["encode", "rotate"], "audit_legacy": ["encode"],
}
MODULES = {
    "cli": ["main", "parse_args"], "server": ["serve", "accept", "report_stats"],
    "handlers": ["dispatch", "handle_get", "handle_put", "handle_delete"],
    "store": ["read_record", "write_record", "delete_record", "lock", "checksum"],
    "audit": ["write_audit", "rotate", "audit_legacy"], "codec": ["encode", "decode"],
}
DOCS = {
    "main": "Entry point: read the flags and run the server.",
    "parse_args": "Turn the command line into a context.",
    "serve": "Accept connections and dispatch each request.",
    "accept": "Accept one client connection.", "report_stats": "Log request counters.",
    "dispatch": "Send a request to the handler for its method.",
    "handle_get": "Read a record and decode it.",
    "handle_put": "Encode the body, store it and audit the write.",
    "handle_delete": "Delete a record and audit the deletion.",
    "read_record": "Read a record under the store lock and check its checksum.",
    "write_record": "Write a record under the store lock with its checksum.",
    "delete_record": "Delete a record under the store lock.",
    "lock": "Take the store's file lock.", "checksum": "CRC of a record body.",
    "encode": "Encode a body for storage.", "decode": "Decode a stored body.",
    "write_audit": "Append an audit entry, rotating the file when it is full.",
    "rotate": "Roll the audit file over.",
    "audit_legacy": "The v1 audit writer, kept for reference; nothing calls it.",
}


def relay(rng):
    """({corpus path: text}, {role: name}) for the relay package."""
    names = {role: rng.choice(pool) for role, pool in ROLES.items()}
    home = {role: mod for mod, roles in MODULES.items() for role in roles}
    files = {"repos/relay/relay/__init__.py": '"""relay: a toy record server."""\n'}
    for mod, roles in MODULES.items():
        imports = {}
        for role in roles:
            for callee in EDGES.get(role, []):
                if home[callee] != mod:
                    imports.setdefault(home[callee], []).append(names[callee])
        head = [f'"""relay.{mod}."""']
        head += [f"from .{m} import {', '.join(sorted(set(ns)))}" for m, ns in sorted(imports.items())]
        body = []
        for role in roles:
            calls = "".join(f"    ctx = {names[c]}(ctx)\n" for c in EDGES.get(role, []))
            body.append(f'def {names[role]}(ctx):\n    """{DOCS[role]}"""\n{calls}    return ctx')
        files[f"repos/relay/relay/{mod}.py"] = "\n".join(head) + "\n\n\n" + "\n\n\n".join(body) + "\n"
    return files, names


def callers(role):
    return [r for r, callees in EDGES.items() if role in callees]
