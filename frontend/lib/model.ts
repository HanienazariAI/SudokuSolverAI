// All live recognition/solving uses the frozen Stage7 backend. No fallback.
import { recognize, solve } from "./stage7-backend";
import type { Board, PuzzleVariant, SolveMode } from "./sudoku";
export function hasConfiguredModel() { return true; }
export async function recognizePuzzle(image: File, _mode?: SolveMode, rotation?: string) { return recognize(image, rotation); }
export async function solvePuzzle(board: Board, _mode: SolveMode, variant: PuzzleVariant = "standard", confirmed = false, recognitionId?: string) {
  if (variant !== "standard") throw new Error("The frozen backend supports standard Sudoku only.");
  return solve(board, confirmed, recognitionId);
}
