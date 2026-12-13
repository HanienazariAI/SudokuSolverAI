export type Board = number[];
export type Difficulty = "Easy" | "Medium" | "Hard";
export type PuzzleVariant = "standard" | "diagonal";
export type SolveMode = "smart" | "classic";

export type Step = {
  failed_search_trials?: number[];
  method?: string;
  candidates?: number[];
  excluded_by_cells?: Record<string,number[]>;
  index: number;
  value: number;
  title: string;
  detail: string;
};

export type Solution = {
  explanationStatus?: string;
  renderingUrl?: string;
  givenMask?: boolean[];
  filledMask?: boolean[];
  recognitionId?: string;
  board: Board;
  steps: Step[];
  elapsedMs: number;
  engine: "local" | "model" | "backend";
  variant?: PuzzleVariant;
};

export type Recognition = {
  recognitionId?: string;
  machineBoard?: Board;
  baselineBoard?: Board;
  displayUrl?: string;
  detectedBoardUrl?: string;
  geometryPath?: "standard" | "observed_local_grid" | "observed_global_grid";
  orientation?: unknown;
  geometryEvidence?: unknown;
  cells?: Array<{index:number;prediction:number;state:string;review:boolean;cropUrl:string;cropSha256?:string;primary?:number;ocr?:{prediction:number;reason:string;raw:Array<{text:string;score:number}>}|null;routing?:string[];reviewGroup?:number[];decision?:{reason:string};scores?:unknown}>;
  provenance?: unknown;
  timings?: Record<string,number>;
  execution?: Record<string,unknown>;
  image?: unknown;
  board: Board;
  uncertain: number[];
  alternatives?: Record<string, number[]>;
  engine: "vision" | "model";
  variant?: PuzzleVariant;
};

export type SavedPuzzle = Solution & {
  machineBoard?: Board;
  id: string;
  puzzle: Board;
  difficulty: Difficulty | "Custom";
  date: string;
  recognition?: Recognition["engine"];
  automated?: boolean;
};

export const DIGITS = [1, 2, 3, 4, 5, 6, 7, 8, 9] as const;
export const EMPTY_BOARD: Board = Array(81).fill(0);
export const DIFFICULTIES: Difficulty[] = ["Easy", "Medium", "Hard"];

export const PUZZLES: Record<Difficulty, Board> = {
  Easy: [..."530070000600195000098000060800060003400803001700020006060000280000419005000080079"].map(Number),
  Medium: [..."000260701680070090190004500820100040004602900050003028009300074040050036703018000"].map(Number),
  Hard: [..."100007090030020008009600500005300900010080002600004000300000010040000007007000300"].map(Number),
};

export function isBoard(value: unknown): value is Board {
  return Array.isArray(value) && value.length === 81
    && value.every((cell) => Number.isInteger(cell) && cell >= 0 && cell <= 9);
}

export function isPeer(first: number, second: number, variant: PuzzleVariant = "standard") {
  const firstRow = Math.floor(first / 9);
  const secondRow = Math.floor(second / 9);
  const firstCol = first % 9;
  const secondCol = second % 9;
  return (variant === "diagonal" && ((firstRow === firstCol && secondRow === secondCol)
    || (firstRow + firstCol === 8 && secondRow + secondCol === 8)))
    || firstRow === secondRow || firstCol === secondCol
    || (Math.floor(firstRow / 3) === Math.floor(secondRow / 3)
      && Math.floor(firstCol / 3) === Math.floor(secondCol / 3));
}

export function candidatesFor(board: Board, index: number, variant: PuzzleVariant = "standard") {
  const used = new Set(board.filter((value, cell) => value && cell !== index && isPeer(cell, index, variant)));
  return DIGITS.filter((digit) => !used.has(digit));
}

export function hasConflicts(board: Board, variant: PuzzleVariant = "standard") {
  return board.some((value, index) => value !== 0 && !candidatesFor(board, index, variant).some((digit) => digit === value));
}

export function cellLabel(index: number) {
  return `R${Math.floor(index / 9) + 1}C${index % 9 + 1}`;
}

export function describePlacement(index: number, value: number, candidates: readonly number[], source: "search" | "model"): Step {
  const coordinate = cellLabel(index);
  if (source === "model") {
    return { index, value, title: "Model placement", detail: `The model solution places ${value} in ${coordinate}.` };
  }
  if (candidates.length === 1) {
    return { index, value, title: "Single candidate", detail: `${coordinate} can only be ${value} after checking its row, column, and 3 × 3 box.` };
  }
  return { index, value, title: "Search placement", detail: `${coordinate} allowed ${candidates.join(", ")}. Choosing ${value} led to a valid complete grid.` };
}

export class AmbiguousPuzzleError extends Error {
  constructor() {
    super("The detected clues allow more than one solution. Compare them with the image before solving.");
  }
}

export function solveLocally(puzzle: Board, requireUnique = false, variant: PuzzleVariant = "standard"): Solution | null {
  if (hasConflicts(puzzle, variant)) return null;

  const start = performance.now();
  const board = [...puzzle];
  const steps: Step[] = [];
  let solution: { board: Board; steps: Step[] } | undefined;
  let solutionCount = 0;
  // Bound the search for difficult or unsatisfiable custom grids.
  let remainingNodes = 50_000;
  let timedOut = false;

  function search(): boolean {
    if (--remainingNodes < 0 || performance.now() - start > 1_000) {
      timedOut = true;
      return false;
    }
    let selected = -1;
    let options: readonly number[] = DIGITS;

    for (let index = 0; index < board.length; index++) {
      if (board[index]) continue;
      const candidates = candidatesFor(board, index, variant);
      if (!candidates.length) return false;
      if (selected === -1 || candidates.length < options.length) {
        selected = index;
        options = candidates;
      }
      if (options.length === 1) break;
    }

    if (selected === -1) {
      solutionCount++;
      solution ??= { board: [...board], steps: [...steps] };
      return !requireUnique || solutionCount > 1;
    }

    for (const value of options) {
      board[selected] = value;
      const step = describePlacement(selected, value, options, "search");
      if (variant === "diagonal") {
        step.detail += " Diagonal constraints are also checked for cells on either main diagonal.";
      }
      steps.push(step);
      if (search()) return true;
      steps.pop();
      if (timedOut) break;
    }
    board[selected] = 0;
    return false;
  }

  search();
  if (timedOut) throw new Error("The local solver reached its search limit for this puzzle.");
  if (solutionCount > 1) throw new AmbiguousPuzzleError();
  return solution ? { ...solution, elapsedMs: performance.now() - start, engine: "local", variant } : null;
}
