"""Ghia, Ghia & Shin (1982) reference data for the lid-driven cavity.

Tabulated centerline velocities for the square cavity at several Reynolds
numbers. `u` is the horizontal velocity along the vertical centerline (x=0.5)
as a function of y; `v` is the vertical velocity along the horizontal centerline
(y=0.5) as a function of x. Values are the classical benchmark from Table I & II.
"""

# y-coordinates for the u-profile (vertical centerline)
Y = [0.0000, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531,
     0.5000, 0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0000]

# x-coordinates for the v-profile (horizontal centerline)
X = [0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344,
     0.5000, 0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0000]

# u along vertical centerline (x = 0.5)
U = {
    100: [0.00000, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662,
          -0.21090, -0.20581, -0.13641, 0.00332, 0.23151, 0.68717, 0.73722,
          0.78871, 0.84123, 1.00000],
    400: [0.00000, -0.08186, -0.09266, -0.10338, -0.14612, -0.24299, -0.32726,
          -0.17119, -0.11477, 0.02135, 0.16256, 0.29093, 0.55892, 0.61756,
          0.68439, 0.75837, 1.00000],
}

# v along horizontal centerline (y = 0.5)
V = {
    100: [0.00000, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507,
          0.17527, 0.05454, -0.24533, -0.22445, -0.16914, -0.10313, -0.08864,
          -0.07391, -0.05906, 0.00000],
    400: [0.00000, 0.18360, 0.19713, 0.20920, 0.22965, 0.28124, 0.30203,
          0.30174, 0.05186, -0.38598, -0.44993, -0.33827, -0.22847, -0.19254,
          -0.15663, -0.12146, 0.00000],
}
