import type { Recognition } from "./sudoku";
/** Historical API compatibility only. Never use a solver to change OCR. */
export function resolveRecognition(recognition: Recognition): Recognition { return recognition; }
