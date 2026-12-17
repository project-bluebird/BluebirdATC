import json
import os
import re
from pathlib import Path
from typing import ClassVar

from bluebird_dt.airspace_generator.airspace_generator import AirspaceGenerator
from bluebird_dt.core import Airspace, Airway, Fixes, Route, Sector
from bluebird_dt.utility.airspace_data import create_sector, load_fixes
from bluebird_dt.utility.paths import SIMPLE_SPRINGFIELD_DIR, SPRINGFIELD_DIR


class SpringfieldAirspaceGenerator(AirspaceGenerator):
    """
    Airspace generator for the full Springfield airspace (several real sectors, with
    JIMMI and NATOR bandboxed into SPRINGFIELD).

    The airspace is defined entirely by the class attributes below, so a variant (e.g.
    :class:`SimpleSpringfieldAirspaceGenerator`) only needs to subclass and override them.

    The full airspace has no ``routes_and_exits.json``: its scenarios are file-driven, so it
    does not need routes. :meth:`generate_airspace` (which returns routes, for scenario
    managers such as Infinite) is only usable on a variant whose data directory has them.
    """

    data_dir: ClassVar[str] = SPRINGFIELD_DIR
    # <name for band-boxed sector>: <names of individual sectors to bandbox>
    bandbox_dict: ClassVar[dict[str, list[str]]] = {"SPRINGFIELD": ["JIMMI", "NATOR"]}

    @classmethod
    def fixes_path(cls) -> str:
        return os.path.join(cls.data_dir, "fixes.csv")

    @classmethod
    def sector_path(cls) -> str:
        return os.path.join(cls.data_dir, "sectors")

    @classmethod
    def airways_path(cls) -> str:
        return os.path.join(cls.data_dir, "airways.json")

    @classmethod
    def routes_path(cls) -> str:
        return os.path.join(cls.data_dir, "routes_and_exits.json")

    def generate_airspace(self) -> tuple[Airspace, list[Route]]:
        """
        Generate an Airspace and Routes.

        Returns
        ----------
        tuple[Airspace, list[Route]]
            A tuple containing the new airspace object and its corresponding routes.
        """
        # Generate airspace and routes.
        airspace = self._airspace_init()
        routes = self._routes_init()

        return airspace, routes

    @classmethod
    def _sectors_init(cls) -> dict[str, Sector]:
        """
        Loads sectors for Springfield from all geojson files in
        :meth:`sector_path`,
        ignoring all hidden files (prefixed with a '.').

        Returns
        -------
        dict[str, Sector]
            A dictionary with the sector names as the keys and its sector object as the corresponding value.

        """

        sector_dir = cls.sector_path()
        sector_paths = [
            os.path.join(sector_dir, f) for f in os.listdir(sector_dir) if os.path.isfile(os.path.join(sector_dir, f))
        ]

        sectors: dict[str, Sector] = {}
        sector_aor: dict[str, Sector] = {}

        for sector_path in sector_paths:
            sector_name = Path(sector_path).stem

            # Ignore hidden files
            if sector_name[0] == ".":
                continue

            sector = create_sector(sector_path)

            if (sector_name_regex := re.search(r"^([A-Z]+)_aor", sector_name)) is not None:
                sector_aor[sector_name_regex.group(1)] = sector
            else:
                sectors[sector_name] = sector

        for key, value in sector_aor.items():
            if (parent_sector := sectors.get(key)) is not None:
                parent_sector.area_of_responsibility = value.volumes
            else:
                raise KeyError(f"Sector with {key}_aor does not exists therefore {key} cannot be matched to it.")

        return sectors

    @classmethod
    def _fixes_init(cls) -> Fixes:
        """
        Loads fixes for Springfield from :meth:`fixes_path`.

        Returns
        -------
        Fixes
            An object which stores all the loaded fixes.
        """
        return load_fixes(fixes_path=cls.fixes_path())

    @classmethod
    def _airways_init(cls, fixes: Fixes) -> dict[str, Airway]:
        """
        Loads airways for Springfield from :meth:`airways_path`.

        Returns
        -------
        dict[str, Airway]
            Returns a dictionary of airways where the key is its identifier as a string,
            and the value the corresponding Airway object.
        """

        with open(cls.airways_path()) as f:
            airway_data = json.load(f)

        airways: dict[str, Airway] = {}

        for key, val in airway_data.items():
            airways[key] = Airway.from_list_of_fixes(key, val["fixes"], 0, 660, fixes)

        return airways

    @classmethod
    def _airspace_init(cls) -> Airspace:
        """
        Function to initialise an Airspace object for Springfield, applying :attr:`bandbox_dict`.

        Returns
        -------
        Airspace
            The Springfield airspace, with sectors bandboxed according to :attr:`bandbox_dict`.
        """
        fixes = cls._fixes_init()

        airspace = Airspace(
            sectors=cls._sectors_init(),
            fixes=fixes,
            airways=cls._airways_init(fixes),
        )
        if cls.bandbox_dict:
            airspace.bandbox_sectors(cls.bandbox_dict)
        return airspace

    @classmethod
    def _routes_init(cls) -> list[Route]:
        """
        Loads routes for Springfield from a json file in
        :meth:`routes_path`.

        Returns
        -------
        list[Route]
            A list of possible routes within the Springfield airspace.

        Raises
        ------
        FileNotFoundError
            If this airspace has no routes file (e.g. the full Springfield airspace).
        """
        if not os.path.isfile(cls.routes_path()):
            raise FileNotFoundError(
                f"{cls.__name__} has no routes ({cls.routes_path()} does not exist). "
                "Routes are only needed for generated scenarios (e.g. Infinite): use SimpleSpringfield for those."
            )
        with open(cls.routes_path()) as f:
            routes_data = json.load(f)

        return [Route(r["route"]) for r in routes_data["mats_routes"]]


class SimpleSpringfieldAirspaceGenerator(SpringfieldAirspaceGenerator):
    """
    Airspace generator for the simplified Springfield airspace: a single SPRINGFIELD sector
    surrounded by background, with no bandboxing.
    """

    data_dir: ClassVar[str] = SIMPLE_SPRINGFIELD_DIR
    bandbox_dict: ClassVar[dict[str, list[str]]] = {}
