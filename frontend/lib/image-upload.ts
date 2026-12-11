import { RequestError } from "./request-error";

export const MAX_IMAGE_SIZE = 5 * 1024 * 1024;
export const IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp"];

export async function readImageUpload(request: Request) {
  if (Number(request.headers.get("content-length")) > MAX_IMAGE_SIZE + 64 * 1024) {
    throw new RequestError("Choose an image no larger than 5 MB.", 413);
  }
  const form = await request.formData().catch(() => null);
  const image = form?.get("image");

  if (!(image instanceof File) || !IMAGE_TYPES.includes(image.type) || !image.size) {
    throw new RequestError("Choose a JPG, PNG, or WebP image.", 400);
  }
  if (image.size > MAX_IMAGE_SIZE) {
    throw new RequestError("Choose an image no larger than 5 MB.", 413);
  }
  return { image, mode: form?.get("mode") };
}
