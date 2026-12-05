from dataclasses import dataclass
from typing import Literal


class SimulationEvent:
    pass

PhysicsRegimeMessage = Literal["contact_enter", "contact_exit", "timeout"]

@dataclass
class ChangePhysicsEvent(SimulationEvent):
    msg: Literal["contact_enter", "contact_exit", "timeout"]


# this can be extended if physics systems need to pass more info to each other