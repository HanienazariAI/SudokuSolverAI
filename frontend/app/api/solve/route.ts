import { solvePuzzle } from "../../../lib/model";
import { RequestError } from "../../../lib/request-error";
import { hasConflicts, isBoard } from "../../../lib/sudoku";
export async function POST(request: Request) {
  const payload = await request.json().catch(()=>null);
  if (!isBoard(payload?.board) || payload?.user_confirmed !== true || (payload.variant ?? "standard") !== "standard")
    return Response.json({error:"Confirm all 81 cells of a valid standard Sudoku before solving."},{status:422});
  if (hasConflicts(payload.board,"standard")) return Response.json({error:"Correct duplicate row, column or box clues first."},{status:422});
  try {
    return Response.json(await solvePuzzle(payload.board,"smart","standard",true,payload.recognition_id));
  } catch(error) {
    return Response.json({error:error instanceof Error ? error.message : "Solve request failed."},{status:error instanceof RequestError ? error.status : 502});
  }
}
