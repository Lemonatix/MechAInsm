from typing import Dict, Any

# Bicyclo[2.2.1]heptane skeleton (used for Camphor, Isoborneol, Borneol)
BICYCLO_221_SKELETON = {
    "atoms": [
        {"id": "1", "x": 150.0, "y": 100.0, "element": 6},  # C1 (bridgehead)
        {"id": "2", "x": 180.0, "y": 120.0, "element": 6},  # C2 (carbonyl / CH-OH)
        {"id": "3", "x": 180.0, "y": 155.0, "element": 6},  # C3
        {"id": "4", "x": 150.0, "y": 175.0, "element": 6},  # C4 (bridgehead)
        {"id": "5", "x": 120.0, "y": 155.0, "element": 6},  # C5
        {"id": "6", "x": 120.0, "y": 120.0, "element": 6},  # C6
        {"id": "7", "x": 150.0, "y": 135.0, "element": 6},  # C7 (bridge)
    ],
    "bonds": [
        {"id": "b1", "begin": "1", "end": "2", "order": 1.0},
        {"id": "b2", "begin": "2", "end": "3", "order": 1.0},
        {"id": "b3", "begin": "3", "end": "4", "order": 1.0},
        {"id": "b4", "begin": "4", "end": "5", "order": 1.0},
        {"id": "b5", "begin": "5", "end": "6", "order": 1.0},
        {"id": "b6", "begin": "6", "end": "1", "order": 1.0},
        {"id": "b7", "begin": "1", "end": "7", "order": 1.0},
        {"id": "b8", "begin": "4", "end": "7", "order": 1.0},
    ]
}

# Cyclohexane (flat skeletal conformation)
CYCLOHEXANE_SKELETON = {
    "atoms": [
        {"id": "1", "x": 150.0, "y": 100.0, "element": 6},
        {"id": "2", "x": 180.0, "y": 117.3, "element": 6},
        {"id": "3", "x": 180.0, "y": 152.0, "element": 6},
        {"id": "4", "x": 150.0, "y": 169.3, "element": 6},
        {"id": "5", "x": 120.0, "y": 152.0, "element": 6},
        {"id": "6", "x": 120.0, "y": 117.3, "element": 6},
    ],
    "bonds": [
        {"id": "b1", "begin": "1", "end": "2", "order": 1.0},
        {"id": "b2", "begin": "2", "end": "3", "order": 1.0},
        {"id": "b3", "begin": "3", "end": "4", "order": 1.0},
        {"id": "b4", "begin": "4", "end": "5", "order": 1.0},
        {"id": "b5", "begin": "5", "end": "6", "order": 1.0},
        {"id": "b6", "begin": "6", "end": "1", "order": 1.0},
    ]
}

# Benzene (symmetric hexagon)
BENZENE_SKELETON = {
    "atoms": [
        {"id": "1", "x": 150.0, "y": 100.0, "element": 6},
        {"id": "2", "x": 180.0, "y": 117.3, "element": 6},
        {"id": "3", "x": 180.0, "y": 152.0, "element": 6},
        {"id": "4", "x": 150.0, "y": 169.3, "element": 6},
        {"id": "5", "x": 120.0, "y": 152.0, "element": 6},
        {"id": "6", "x": 120.0, "y": 117.3, "element": 6},
    ],
    "bonds": [
        {"id": "b1", "begin": "1", "end": "2", "order": 2.0},
        {"id": "b2", "begin": "2", "end": "3", "order": 1.0},
        {"id": "b3", "begin": "3", "end": "4", "order": 2.0},
        {"id": "b4", "begin": "4", "end": "5", "order": 1.0},
        {"id": "b5", "begin": "5", "end": "6", "order": 2.0},
        {"id": "b6", "begin": "6", "end": "1", "order": 1.0},
    ]
}

# Carbonyl Group template
CARBONYL_SKELETON = {
    "atoms": [
        {"id": "1", "x": 120.0, "y": 135.0, "element": 6},  # Carbon
        {"id": "2", "x": 150.0, "y": 135.0, "element": 8},  # Oxygen
    ],
    "bonds": [
        {"id": "b1", "begin": "1", "end": "2", "order": 2.0}
    ]
}

SKELETON_TEMPLATES = {
    "bicyclo_221": BICYCLO_221_SKELETON,
    "cyclohexane": CYCLOHEXANE_SKELETON,
    "benzene": BENZENE_SKELETON,
    "carbonyl": CARBONYL_SKELETON
}
