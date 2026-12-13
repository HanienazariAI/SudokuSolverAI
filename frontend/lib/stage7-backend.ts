import { RequestError } from "./request-error";
import { acceptedRecognitionIdentity } from './recognition-identities';
import { assetURL, flatten, outcomeMessage, solveBody, verifyMasks } from "./stage7-contract";
import { type Board, type Recognition, type Solution } from "./sudoku";

export function backendBase() {
  const value = process.env.SUDOKU_MODEL_URL?.trim() || "http://127.0.0.1:8765/api/v1/sudoku";
  const parsed = new URL(value);
  if (!["http:","https:"].includes(parsed.protocol) || parsed.username || parsed.password || parsed.search || parsed.hash) throw new RequestError("Invalid backend URL configuration.",503);
  return value.replace(/\/+$/,"");
}
async function backendResponse(path: string, body: FormData | Record<string,unknown>) {
  let response: Response;
  try {
    response = await fetch(backendBase()+path,{method:"POST",body:body instanceof FormData ? body : JSON.stringify(body),
      headers:body instanceof FormData ? undefined : {"Content-Type":"application/json"},cache:"no-store",signal:AbortSignal.timeout(70_000)});
  } catch { throw new RequestError("The real backend is unavailable or timed out. Start the Stage 7 service and retry; no local OCR fallback was used.",503); }
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new RequestError(error?.error?.message || `Backend HTTP ${response.status}`, response.status);
  }
  return response;
}
export async function callBackend(path: string, body: FormData | Record<string,unknown>) {
  const response = await backendResponse(path, body);
  const value = await response.json().catch(()=>null);
  if (!value || typeof value !== "object") throw new RequestError("Invalid backend response.",502);
  return value;
}
export async function previewOrientation(image: File, rotation: string) {
  const form = new FormData();
  form.set("image", image);
  form.set("rotation", rotation);
  const response = await backendResponse("/orientation", form);
  if (response.headers.get("content-type") !== "image/png") throw new RequestError("Invalid image preview.", 502);
  return new Response(response.body, { headers: { "Content-Type": "image/png", "Cache-Control": "no-store" } });
}
export async function recognize(image: File, rotation?: string): Promise<Recognition> {
  const form=new FormData(); form.set("image",image);
  if (rotation !== undefined) form.set("rotation", rotation);
  const data=await callBackend("/recognize",form);
  if (data.status!=="review_required" || !data.raw_grid) throw new RequestError(outcomeMessage(data.status),422);
  if (!acceptedRecognitionIdentity(data.provenance?.architecture,data.provenance?.freeze_sha256)) throw new RequestError("Backend recognition does not match an approved frozen architecture.",502);
  const board=flatten(data.raw_grid), baselineBoard=flatten(data.baseline_grid);
  if (!/^[a-f0-9]{32}$/.test(data.recognition_id) || !Array.isArray(data.cells) || data.cells.length!==81) throw new RequestError("Incomplete backend recognition.",502);
  const cells: NonNullable<Recognition['cells']>=data.cells.map((cell: Record<string,unknown>,i:number)=>{
    if (cell.index!==i || cell.prediction!==board[i] || typeof cell.review_required!=="boolean" || !["uncertain","predicted_blank","predicted_digit"].includes(String(cell.value_state))) throw new RequestError("Invalid backend cell order or state.",502);
    const peers=cell.review_group_indices??[];
    if (!Array.isArray(peers)||peers.some((v:unknown)=>!Number.isInteger(v)||Number(v)<0||Number(v)>80)) throw new RequestError('Invalid review group.',502);
    return {index:i,prediction:board[i],state:String(cell.value_state),review:cell.review_required as boolean,cropUrl:assetURL(cell.crop_url),cropSha256:typeof cell.crop_sha256==="string" ? cell.crop_sha256 : undefined,primary:baselineBoard[i],ocr:cell.ocr as NonNullable<Recognition['cells']>[number]['ocr'],routing:cell.routing as string[],decision:cell.decision as {reason:string},reviewGroup:peers as number[],scores:cell.scores};
  });
  return {board:[...board],uncertain:cells.filter(c=>c.review).map(c=>c.index),engine:"model",variant:"standard",
    recognitionId:data.recognition_id,machineBoard:[...board],baselineBoard,displayUrl:assetURL(data.display_url),detectedBoardUrl:data.detected_board_url?assetURL(data.detected_board_url):undefined,cells,geometryPath:data.detection?.geometry_path,geometryEvidence:data.detection,orientation:data.input_compatibility,provenance:data.provenance,timings:data.timings_seconds,execution:data.execution,image:data.image};
}
export async function solve(board: Board, confirmed: boolean, recognitionId?: string): Promise<Solution> {
  let body: ReturnType<typeof solveBody>;
  try {body=solveBody(board,confirmed,recognitionId);} catch(error) {throw new RequestError((error as Error).message,422);}
  if (!recognitionId) {
    const manual=await callBackend("/manual",{confirmed_grid:body.confirmed_grid,user_confirmed:true});
    if (!/^[a-f0-9]{32}$/.test(manual.recognition_id)) throw new RequestError("Manual session creation failed.",502);
    body.recognition_id=manual.recognition_id;
  }
  const data=await callBackend("/solve",body);
  if (data.status!=="unique_solution") throw new RequestError(outcomeMessage(data.status),422);
  const solved=flatten(data.solution);let masks;
  try { masks=verifyMasks(board,solved,data.given_mask,data.filled_mask); } catch(error) {throw new RequestError((error as Error).message,502);}
  return {board:solved,engine:"backend",variant:"standard",elapsedMs:(data.elapsed_seconds ?? 0)*1000,
    steps:data.steps,explanationStatus:data.explanation_status,
    ...masks,renderingUrl:assetURL(data.rendering.url),recognitionId:data.recognition_id};
}
