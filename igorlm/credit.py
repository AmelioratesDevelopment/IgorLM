"""The author credit shown in every about, settings and status display.

A voluntary credit line: the licence is plain MIT (LICENSE), which asks only that the
copyright notice be kept. The credit stays where it has always been shown.

This is the text's only definition. Python surfaces import it (server.doctor(),
catalog_panel's About facts); settings_page fills the {{CREDIT}} marker of the Settings
footer and About panel from it; `igorlmctl status` reads the assignment line below as text
(it must print the credit in a tree that cannot be imported), so it must stay one line of
the form CREDIT = "...". tests/test_credit_line.py pins every
surface and the single definition site. No imports, so the system python3 can load it without
the venv.
"""

CREDIT = "IgorLM, created by Blake Azuela"
