import { readImageUpload } from "../../../lib/image-upload";
import { recognizePuzzle } from "../../../lib/model";
import { RequestError } from "../../../lib/request-error";
export async function POST(request: Request) {
  try {
    const {image, rotation} = await readImageUpload(request);
    const recognition = await recognizePuzzle(image, undefined, rotation);
    return Response.json({recognition, review:"Check all 81 cells, including blanks. Then explicitly confirm the entire table before solving."});
  } catch(error) {
    return Response.json({error:error instanceof Error ? error.message : "Recognition failed."}, {status:error instanceof RequestError ? error.status : 502});
  }
}
