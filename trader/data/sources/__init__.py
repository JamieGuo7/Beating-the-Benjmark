"""
Downloaders for data beyond constituent prices, one module per source.

Each was promoted from `trials/` after passing its trial (see the log in
`trials/README.md`). Nothing here runs on import. `python -m trader.data.collector`
runs them all; each is also its own `python -m` entry point that writes under
`data/raw/`.
"""

import os
import tempfile
from pathlib import Path

import certifi

AVAST_CA = Path(r"C:\ProgramData\Avast Software\Avast\wscert.pem")


def trust_local_ca():
    """
    Make downloads work behind Avast's HTTPS scanning.

    Avast re-signs HTTPS traffic with its own root, which breaks Yahoo
    (curl_cffi) and anything using requests with a certificate error. Does
    nothing on a machine without Avast, or if a bundle is already configured.
    """
    if not AVAST_CA.exists() or "CURL_CA_BUNDLE" in os.environ:
        return
    bundle = Path(tempfile.gettempdir()) / "trader_ca_bundle.pem"
    bundle.write_bytes(Path(certifi.where()).read_bytes() + b"\n" + AVAST_CA.read_bytes())
    os.environ["CURL_CA_BUNDLE"] = str(bundle)
    os.environ["REQUESTS_CA_BUNDLE"] = str(bundle)
