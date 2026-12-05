import pytest

from two_link_jump.model import Actuator, Leg
from two_link_jump.ocp import Drive


@pytest.fixture
def leg():
    return Leg(0.393, 0.393, 0.5, 0.35, 7.93675, 0.4987, 0.5008, 1.6, 0.3)


@pytest.fixture
def drive():
    return Drive(0.9, 0.106, 0.106103, 0.073, 104.0, 44.4, 397.94, 2.5054e-4)


@pytest.fixture
def linear_leg():
    # ishiyama all.STEP geometry and masses (configs/ishiyama_linear.toml)
    act = Actuator(0.100, 0.100, 0.022, 0.1573, 3.0e-4, 0.3847, 0.2349, 7.74e-3)
    return Leg(0.200, 0.200, 0.6486, 0.1709, 0.06725, 0.5088, 0.3538, 1.5, 0.7, act)


@pytest.fixture
def linear_drive():
    # synthetic motor constants: software check only, not a design value
    return Drive(1.0, 20.0, 20.0, 2.0, 10.0, 48.0, 2.0, 0.0)
