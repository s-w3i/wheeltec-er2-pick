# Model sources

The robot visual and collision meshes, SRDF, joint limits, and solver settings are local copies from the running Wheeltec MoveIt deployment. The simulator preserves the base, lift, head, arm, fingers and wrist mount. The simulation copy of the gripper COLLADA mesh omits the embedded three-piece camera shell from its visual and collision geometry, retaining the mechanical bracket. The separate deployed wrist housing mesh is named D435i_Solid.stl. The physical wrist camera is a Dabai DC1.

- **Water bottle.** Ian Chen’s [Gazebo Fuel model, version 3](https://app.gazebosim.org/iche033/fuel/models/Water%20Bottle) is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The upstream [Microsoft Water Bottle](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/WaterBottle) credits Microsoft and uses CC0. The simulation repackages the textured mesh, scales it to a graspable diameter, and adds mass and collision geometry.
- **Can.** Open Robotics’ [Coke Can, version 3](https://app.gazebosim.org/OpenRobotics/fuel/models/Coke%20Can) is distributed under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The simulation preserves the original printed artwork and mesh, recenters and scales the geometry, and supplies a cylindrical collision shape.
- **Instant noodle cup.** The tapered cup mesh, rolled rim, foil lid, peel tab, and sleeve and lid artwork were created for this simulation.
- **Paper shopping bag.** The gusseted kraft-paper mesh, paper texture and two flat handles were created locally for this simulation. The empty bag is modeled as a 32 g rigid body. Separate contact shapes leave the mouth and both handle openings clear.
- **Table.** The tabletop, frame and maple-pattern material were created for this simulation. Object masses, contact friction and table dimensions are simulation assumptions.

The default `noodles_mini` model reuses the standard cup artwork and meshes at 80% linear scale. The contact bands, foil tab and inertial centre scale with the visual geometry. Mass and inertia assume the same average density.
