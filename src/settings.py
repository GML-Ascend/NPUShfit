# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path

VERSION = "1.0"
HOME = (
    Path(os.getenv("NPUSHIFT_HOME", Path.home() / ".local" / "share" / "npushift"))
    .expanduser()
    .resolve()
)
