import pytest

from two_link_jump.model import Leg
from two_link_jump.ocp import Drive


@pytest.fixture
def leg():
    return Leg(0.393, 0.393, 0.5, 0.35, 7.93675, 0.4987, 0.5008, 1.6, 0.3)


@pytest.fixture
def drive():
    return Drive(16.0, 0.9, 0.106, 0.106103, 0.073, 104.0, 44.4, 397.94, 2.5054e-4)
