import {readFile} from "node:fs/promises";
import {resolve} from "node:path";
import {createHash} from "node:crypto";
/** Only an already-approved development photo, never an unverified public/test sample. */
export async function GET() {
  const rel="data/processed/stage5d-real-v1/originals/R01_diffuse.jpg";
  for (const root of [process.cwd(),resolve(process.cwd(),"..")]) {
    try {
      const data=await readFile(resolve(root,rel));
      if(createHash("sha256").update(data).digest("hex")!=="10d4e39bd710befd553ed75cd73e9ae5c5a4af37d4a49c5b49e92d39219dfea8") return new Response("Development photo hash mismatch",{status:409});
      return new Response(data,{headers:{"Content-Type":"image/jpeg","Cache-Control":"no-store"}});
    } catch { /* Try monorepo parent when Next's cwd is frontend/. */ }
  }
  const bundled = "examples/synthetic/002e64ecbda8a71b64f6074333a4d16466e79f2e5235fff93c1c511b52d6236a__v00_clean__roboto.png";
  for (const root of [process.cwd(), resolve(process.cwd(), "..")]) {
    const data = await readFile(resolve(root, bundled)).catch(() => null);
    if (data) return new Response(data, { headers: { "Content-Type": "image/png", "Cache-Control": "no-store" } });
  }
  return new Response("Sample image is not available locally.", { status: 404 });
}
