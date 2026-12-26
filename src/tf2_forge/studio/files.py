"""Read models and textures through Forge's configured asset mounts."""

import struct
import zipfile

from tf2_forge.assets import AssetCatalog

# An unavailable or malformed asset can be skipped without hiding failures in the renderer.
ASSET_ERRORS = (OSError, ValueError, LookupError, OverflowError, struct.error, zipfile.BadZipFile)


class GameFS:
    def __init__(self, catalog: AssetCatalog):
        self.catalog = catalog

    def __contains__(self, key: str) -> bool:
        return self.catalog.get(key) is not None

    def read(self, key: str) -> bytes:
        asset = self.catalog.get(key)
        if asset is None:
            raise FileNotFoundError(key)
        return asset.read_bytes()
