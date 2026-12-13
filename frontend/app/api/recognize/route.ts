import { readImageUpload } from "../../../lib/image-upload";
import { recognizePuzzle } from "../../../lib/model";
import { RequestError } from "../../../lib/request-error";

export async function POST(request: Request) {
  try {
    const { image, mode, rotation } = await readImageUpload(request);
    return Response.json(await recognizePuzzle(image, mode === "classic" ? "classic" : "smart", rotation));
  } catch (error) {
    if (error instanceof RequestError) return Response.json({ error: error.message }, { status: error.status });
    return Response.json({ error: "The puzzle image could not be processed." }, { status: 502 });
  }
}
