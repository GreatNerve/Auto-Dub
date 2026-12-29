"""Keeps the tests away from the settings, logs and volumes of an Auto-Dub that is in use."""

import os
import tempfile

# Before anything from autodub is imported, as it looks up this folder at once.
os.environ["APPDATA"] = tempfile.mkdtemp(prefix="autodub-tests-")
