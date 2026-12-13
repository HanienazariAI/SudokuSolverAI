# Controlled v1.1 demonstration images

Both PNGs derive from the bundled synthetic Train image in the parent directory and share its label file. Neither is an independently collected photo or a held-out test board.

- `tilted.png` adds deterministic piecewise-linear changes to line spacing and then a projective warp. Its construction is in `tests/test_product_geometry_orientation.py`.
- `rotated-left.png` is the same Train example rotated 90 degrees counterclockwise. Choose **Rotate right** once before confirming orientation.
