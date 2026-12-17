# Copyright 2025 Asaph Zylbertal & Sam Pink
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np


def moment_for_circle(mass, inner_radius, outer_radius, offset=(0, 0)):
    """Moment of inertia of a (hollow) circle, same formula as pymunk.moment_for_circle."""
    return mass * (inner_radius ** 2 + outer_radius ** 2) / 2 + mass * (offset[0] ** 2 + offset[1] ** 2)


class Body:
    """Rigid body state, a lightweight stand-in for pymunk.Body.

    State is stored in one float64 array [x, y, vx, vy, angle, angular_velocity, bias_vx,
    bias_vy, bias_w] that the C++ physics core updates in place (the bias velocities are the
    solver's penetration-recovery velocities, carried over to the next physics substep). `position` and `velocity` return copies, so they can
    be stored (e.g. as a predator target) without aliasing the live state.
    """

    def __init__(self, mass, moment):
        self.mass = mass
        self.moment = moment
        self.state = np.zeros(9, dtype=np.float64)

    @property
    def position(self):
        return self.state[0:2].copy()

    @position.setter
    def position(self, value):
        self.state[0] = value[0]
        self.state[1] = value[1]

    @property
    def velocity(self):
        return self.state[2:4].copy()

    @velocity.setter
    def velocity(self, value):
        self.state[2] = value[0]
        self.state[3] = value[1]

    @property
    def angle(self):
        return float(self.state[4])

    @angle.setter
    def angle(self, value):
        self.state[4] = value

    @property
    def angular_velocity(self):
        return float(self.state[5])

    @angular_velocity.setter
    def angular_velocity(self, value):
        self.state[5] = value

    def apply_impulse_at_local_point(self, impulse, point=(0, 0)):
        """Apply an impulse given in body coordinates at the centre of mass (point must be (0, 0))."""
        c, s = np.cos(self.state[4]), np.sin(self.state[4])
        self.state[2] += (impulse[0] * c - impulse[1] * s) / self.mass
        self.state[3] += (impulse[0] * s + impulse[1] * c) / self.mass
