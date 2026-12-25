# SPDX-License-Identifier: Apache-2.0
import zipapp
from pathlib import Path

root = Path(__file__).resolve().parent
dest = root / "dist" / "npushift.pyz"
dest.parent.mkdir(exist_ok=True)
zipapp.create_archive(
    root / "src",
    dest,
    interpreter="/usr/bin/env python",
    main="console:main",
    filter=lambda p: p.suffix == ".py" and len(p.parts) == 1,
)
print(dest)
