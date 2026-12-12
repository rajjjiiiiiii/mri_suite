"""Synthetic input data for the example scripts.

Most examples read the user's own scans from ``data/...``.  For each of those
examples, the file in this package with the same name (``t1_t2_mapping.py`` for
``01_t1_t2_mapping.py``) has a ``make(data_dir)`` function that writes
small synthetic files with the names and acquisition parameters the example expects, so
the example can be run end to end without any patient data:

    python examples/run_example.py 01          # one example
    python examples/run_example.py --all       # every example
    python examples/run_example.py --list      # which generators exist

A generator may declare ``REQUIRES = ["antspynet"]`` (third-party packages that are not
installed with the base package); the runner then skips the example when one is missing.
"""
