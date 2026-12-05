## Simulation of satellites contacting in orbit

Goal:
Simulate two satellites in orbit that come to contact, separate, and enter new
orbits. The orbital mechanics stays long macro time steps whereas the contact 
interactions need to have minute micro steps. These two regimes need to be able
work in the same simulation, stay reconciled, and be able to handle massive
time speed ups.


initial plan:

Architecture:
- Have a single "Simulator" that has multiple physics engines for the types of 
  simulation regimes (currently leaving simple to macro and micro but this
  could be extended/adapted as needed)
- Each PhysicsEngine has one or more physics systems that handle the actual 
  computation for a given physical interaction. The idea is to be able to "hook"
  or "unhook" different aspects of the physics simulation to either regime.
- The Macro engine will currently only handle orbital mechanics
- The Micro engine will begin with just modelling normal contact but if time allows,
  will be expanded (ex. friction)
- The individual systems will likely emit events


Methodology:
- The simulator defaults to the macro state, propagrating orbits until contact is
  detected
- If contact, the simulator switches the active physics engine micro, computes
  the interaction, then hands off back to the macro engine