import { execFile } from "node:child_process";
import { delimiter, join } from "node:path";
import { RequestError } from "./request-error";
import { isBoard, type Recognition } from "./sudoku";

export function readRecognition(value: unknown, engine: Recognition["engine"]): Recognition {
  if (!value || typeof value !== "object" || !("board" in value) || !isBoard(value.board)) {
    throw new RequestError("The recognition engine returned an invalid grid.", 502);
  }
  const indices = "uncertain" in value ? value.uncertain : [];
  if (!Array.isArray(indices) || !indices.every((index) => Number.isInteger(index) && index >= 0 && index < 81)) {
    throw new RequestError("The recognition engine returned invalid cell positions.", 502);
  }
  const variant = "variant" in value ? value.variant : "standard";
  if (variant !== "standard" && variant !== "diagonal") throw new RequestError("Unsupported puzzle variant.", 502);
  const alternatives = "alternatives" in value ? value.alternatives : undefined;
  if (alternatives !== undefined && (
    !alternatives || typeof alternatives !== "object" || Array.isArray(alternatives)
    || !Object.entries(alternatives).every(([index, digits]) =>
      /^(0|[1-7]?[0-9]|80)$/.test(index) && indices.includes(Number(index))
      && Array.isArray(digits) && digits.length >= 1 && digits.length <= 9
      && digits.every((digit) => Number.isInteger(digit) && digit >= 1 && digit <= 9))
  )) throw new RequestError("The recognition engine returned invalid digit alternatives.", 502);
  return { board: value.board, uncertain: [...new Set<number>(indices)], engine, variant,
    alternatives: alternatives as Recognition["alternatives"] };
}

export async function recognizeLocally(image: File): Promise<Recognition> {
  const directory = process.cwd();
  const windows = process.platform === "win32";
  const localBin = windows ? ".venv\\Scripts" : ".venv/bin";
  const pathKey = Object.keys(process.env).find((key) => key.toUpperCase() === "PATH") ?? "PATH";
  const pythonPath = [localBin, process.env[pathKey]].filter(Boolean).join(delimiter);
  const python = process.env.SUDOKU_VISION_PYTHON?.trim() || (windows ? "python.exe" : "python3");
  const content = Buffer.from(await image.arrayBuffer());

  const response = await new Promise<string>((resolve, reject) => {
    const child = execFile(/* turbopackIgnore: true */ python, [join(directory, "vision", "recognize.py")], {
      cwd: directory,
      timeout: 12_000,
      maxBuffer: 32 * 1024,
      env: { ...process.env, [pathKey]: pythonPath, OPENCV_IO_MAX_IMAGE_PIXELS: "16000000" },
    }, (error, output, stderr) => {
      if (error) {
        const unavailable = error.code === "ENOENT" || stderr.includes("ModuleNotFoundError");
        reject(new RequestError(
          unavailable ? "Local vision needs the Python dependencies listed in the project README."
            : "The image could not be processed. Try a smaller or clearer photo.",
          unavailable ? 503 : 422,
        ));
        return;
      }
      resolve(output);
    });
    child.stdin?.on("error", () => { /* The process callback reports startup and exit errors. */ });
    child.stdin?.end(content);
  });

  let result;
  try {
    result = JSON.parse(response);
  } catch {
    throw new RequestError("The vision engine returned an unreadable response.", 502);
  }
  if (typeof result?.error === "string") throw new RequestError(result.error, 422);
  return readRecognition(result, "vision");
}
