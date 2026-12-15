"""``python -m suretick serve``: the same as the ``suretick`` command, for when the command is not on PATH."""

import sys

from .cli import main

sys.exit(main())
