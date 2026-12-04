"""
Shared pytest configuration.

Tests import the installed package (``uv sync`` installs it in editable mode),
exactly as users do; there is no sys.path manipulation or module aliasing here.
"""
