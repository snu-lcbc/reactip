"""Shared defaults and conversion constants for ReactIP.

Single source of truth for the values that must agree across the calculator,
the library API (:mod:`reactip.se_gsm`), and the CLIs (``run_se_gsm.py``,
``reactip_calculator.py``). Kept dependency-light (``ase.units`` only) so that
importing it never triggers a torch/nequip model import.
"""

from __future__ import annotations

from ase import units as _ase_units

#: 1 eV in kcal/mol, derived from ``ase.units`` so every conversion in the
#: package shares ASE's CODATA values (= 23.060548...).
EV_TO_KCAL_MOL: float = 1.0 / (_ase_units.kcal / _ase_units.mol)

#: Default safety thresholds shared by every entry point. 500 eV/A is the
#: validated SE-GSM production cap: string growth transiently creates close
#: contacts whose forces exceed 100 eV/A but recover, while genuinely fused or
#: dissociated geometries blow far past 500. The energy guard rejects |E|
#: beyond any physical value for the <=8-heavy-atom training domain.
DEFAULT_MAX_FORCE: float = 500.0
DEFAULT_MAX_ABS_ENERGY: float = 10000.0

#: Validated SE-GSM production string settings (see
#: ``docs/pygsm_workflow_and_parameters.md`` for the parameter survey).
DEFAULT_NUM_NODES: int = 30
DEFAULT_COORDINATE_TYPE: str = "DLC"
