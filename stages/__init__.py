"""Modular stage-by-stage accuracy pipeline for container corrugation & damage."""
CLASS_NAMES = {0: "B", 1: "D1", 2: "T", 3: "D2"}
CLASS_COLORS_BGR = {
    0: (180, 110, 40),   # B  (trough flat)   - blue/teal
    1: (40, 190, 240),   # D1 (web B -> T)    - amber/yellow
    2: (60, 70, 230),    # T  (crest flat)    - red
    3: (90, 200, 90),    # D2 (web T -> B)    - green
}
PITCH_MM = 278.0
NOMINAL_WIDTHS_MM = [70.0, 68.0, 72.0, 68.0]  # B, D1, T, D2
