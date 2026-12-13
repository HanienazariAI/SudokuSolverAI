import { readImageUpload } from "../../../lib/image-upload";
import { previewOrientation } from "../../../lib/stage7-backend";
import { RequestError } from "../../../lib/request-error";

export async function POST(request: Request) {
  try {
    const { image, rotation } = await readImageUpload(request);
    return await previewOrientation(image, rotation ?? "0");
  } catch (error) {
    return Response.json({ error: error instanceof Error ? error.message : "The image preview failed." },
      { status: error instanceof RequestError ? error.status : 502 });
  }
}
