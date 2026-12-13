# Changelog

## v1.1.1

- Reflow the Smart AI workspace around available content width, keeping the Sudoku board square.
- Show equal-width rotation controls, then separate confirmation, change-image and remove-image actions.
- Show the orientation instructions and actual recognition status in the workspace.
- Add a browser regression check for the release's orientation layout and live recognition flow.

## v1.1.0

- Preview the canonical image and rotate it in lossless quarter-turns before starting recognition.
- Recover a single completely bounded grid from supported internal lines and crossings after standard detection returns `not_found`.
- Render a local geometry preview by mapping all 81 source cell polygons directly into the same row-major display grid.
- Record the recognition path, crop hashes, original/derived image hashes and rotation transform.
- Preserve the standard detector, trained weights, Group-based Fusion, the human review gate, and the 1.5 GiB macOS memory policy.
- Provide a sealed release manifest, geometry and orientation tests, and a live loopback smoke procedure.

## Previous stable release

Commit `b8fdcae385ca2b471abcbba87d9f5c6141c78a52` is the rollback point. Its release supports standard detection and the original macOS memory settings.
