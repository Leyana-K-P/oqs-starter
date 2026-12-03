"""
oqs — Open Quantum Systems starter package (PH5212/PH6212).

Usage:
    from oqs import states
    rho = states.density(states.bell_state("phi+"))
"""

"""
    Group-1
"""
from . import states

__all__ = ["states"]
