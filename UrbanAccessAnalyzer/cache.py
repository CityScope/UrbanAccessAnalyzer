"""Cache folder of UrbanAccessAnalyzer (the OSM extracts): see :mod:`geohierarchy.cache` for the order of precedence."""

from pathlib import Path
from typing import Optional, Union

from geohierarchy.cache import package_cache_dir, set_cache_root


def set_cache_dir(path: Union[str, Path]) -> Path:
    """Use ``path`` as the whole cache folder of UrbanAccessAnalyzer in this process and the processes it starts (beats the environment variables and the shared root).

    Args:
        path: The folder (created when it is first written to).

    Returns:
        The resolved folder.
    """
    return set_cache_root(path, package="urbanaccessanalyzer")


def get_osm_dir(cache_dir: Optional[Union[str, Path]] = None, create: bool = True) -> Path:
    """Folder for ``.osm.pbf`` extracts: ``cache_dir`` as given, else the package's cache folder (``<root>/osm`` in the shared root).

    Args:
        cache_dir: Explicit folder; returned as is.
        create: Create the folder if missing.

    Returns:
        The OSM cache folder.
    """
    return package_cache_dir("", "URBANACCESSANALYZER_CACHE_DIR", "osm", cache_dir, create)
