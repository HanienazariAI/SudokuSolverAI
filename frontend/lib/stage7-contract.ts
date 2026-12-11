/** Pure contract functions: no OCR/solver/fallback or reference labels. */
export type FlatBoard = number[];
export function validBoard(value: unknown): value is FlatBoard {
  return Array.isArray(value) && value.length === 81 && value.every(v => Number.isInteger(v) && v >= 0 && v <= 9);
}
export function flatten(value: unknown): FlatBoard {
  if (!Array.isArray(value) || value.length !== 9 || value.some(r => !Array.isArray(r) || r.length !== 9) || !validBoard(value.flat())) throw new Error("Backend returned an invalid 9×9 grid.");
  return value.flat() as FlatBoard;
}
export function assetURL(value: unknown): string {
  if (typeof value !== "string" || !/^\/api\/v1\/sudoku\/recognitions\/[a-f0-9]{32}\/assets\/(display|detected|cell-[0-8][0-9]|[a-f0-9]{32})\.png$/.test(value)) throw new Error("Backend returned an invalid asset reference.");
  return value.replace("/api/v1/sudoku", "/api/backend-assets");
}
export function solveBody(board: FlatBoard, confirmed: boolean, recognitionId?: string) {
  if (confirmed !== true) throw new Error("Confirm that you checked all 81 cells before solving.");
  if (!validBoard(board)) throw new Error("Enter exactly 81 integer values from 0 to 9.");
  if (recognitionId !== undefined && !/^[a-f0-9]{32}$/.test(recognitionId)) throw new Error("Invalid recognition session. Upload again.");
  return { schema_version: 1, recognition_id: recognitionId, user_confirmed: true,
    confirmed_grid: Array.from({length: 9}, (_, i) => board.slice(i * 9, i * 9 + 9)), variant: "standard" };
}
export function verifyMasks(givens: FlatBoard, solved: FlatBoard, given: unknown, filled: unknown) {
  const mask = (x: unknown): boolean[] => {
    if (!Array.isArray(x) || x.length !== 9 || x.some(r => !Array.isArray(r) || r.length !== 9) || x.flat().some(v => typeof v !== "boolean")) throw new Error("Invalid backend color mask.");
    return x.flat() as boolean[];
  };
  const g = mask(given), f = mask(filled);
  if (!validBoard(solved) || solved.some((v,i) => v === 0 || (givens[i] !== 0 && givens[i] !== v) || g[i] !== (givens[i] !== 0) || f[i] !== (givens[i] === 0))) throw new Error("Solution changed a confirmed clue or returned invalid masks.");
  for (let k=0;k<9;k++) {
    const row = solved.slice(k*9,k*9+9), col = Array.from({length:9},(_,r)=>solved[r*9+k]);
    const box = Array.from({length:9},(_,n)=>solved[(Math.floor(k/3)*3+Math.floor(n/3))*9+(k%3)*3+n%3]);
    if ([row,col,box].some(unit=>new Set(unit).size!==9)) throw new Error("Backend solution violates Sudoku constraints.");
  }
  return {givenMask:g, filledMask:f};
}
export function outcomeMessage(status: string): string {
  const messages: Record<string,string> = {
    uncertain:"The grid boundary is uncertain. Please take a clearer, complete photo.",
    ambiguous:"More than one possible grid was found. Photograph only the target Sudoku.",
    not_found:"The Sudoku grid could not be verified reliably. Use a clear photo with good lighting and include the whole board; faint borders or surrounding frames may prevent detection.",
    invalid_input:"The image could not be decoded. Use a valid JPG, PNG, or WebP.",
    invalid_geometry:"The cell geometry is invalid. Please take another photo.",
    conflicts:"Confirmed clues contain duplicates. Correct the highlighted conflicts.",
    no_solution:"The confirmed grid has no solution. Review all clues against the image.",
    multiple_solutions:"The confirmed grid has multiple solutions. Check for missed or incorrect clues.",
    timeout:"The solver reached its time limit. No unique solution was claimed.",
    review_required:"Check all 81 cells, including blanks, and explicitly confirm the table.",
  };
  return messages[status] ?? "The backend could not complete this request.";
}
