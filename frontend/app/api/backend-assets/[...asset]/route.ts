import { backendBase } from "../../../../lib/stage7-backend";
export async function GET(_request: Request, context: {params: Promise<{asset:string[]}>}) {
  const {asset}=await context.params;
  const path=asset.join("/");
  if (!/^recognitions\/[a-f0-9]{32}\/assets\/(display|detected|cell-[0-8][0-9]|[a-f0-9]{32})\.png$/.test(path)) return new Response("Invalid asset",{status:404});
  try {
    const result=await fetch(backendBase()+"/"+path,{cache:"no-store",signal:AbortSignal.timeout(15_000)});
    if (!result.ok || !result.headers.get("content-type")?.startsWith("image/png")) return new Response("Backend asset unavailable",{status:result.ok ? 502 : result.status});
    return new Response(result.body,{headers:{"Content-Type":"image/png","Cache-Control":"no-store","X-Content-Type-Options":"nosniff"}});
  } catch {return new Response("Backend unavailable",{status:503});}
}
