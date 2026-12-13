"use client";
import CellAnalysis from "./cell-analysis";

import {
  Activity, ArrowLeft, ArrowRight, BrainCircuit, Check, CheckCircle2, ChevronDown, ChevronLeft,
  ChevronRight, Clock3, CloudUpload, FileImage, Focus, Grid2X2, History, Info, Keyboard, Layers3, LayoutDashboard,
  Lightbulb, Moon, Play, RotateCcw, RotateCw, ScanLine, Settings2, Sparkles, Sun, Trash2, Trophy, X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent, KeyboardEvent, ReactNode } from "react";
import {
  Board, candidatesFor, cellLabel, DIFFICULTIES, Difficulty, DIGITS, EMPTY_BOARD,
  isBoard, isPeer, solveLocally, PUZZLES, Recognition, SavedPuzzle, Solution, SolveMode, PuzzleVariant,
} from "../lib/sudoku";

type View = "dashboard" | "solver" | "solutions" | "explanation" | "about";
type PuzzleDifficulty = Difficulty | "Custom";

const NAVIGATION = [
  { view: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { view: "solver", label: "Solve Sudoku", icon: Grid2X2 },
  { view: "solutions", label: "Solutions", icon: History },
  { view: "explanation", label: "AI Explanation", icon: BrainCircuit },
  { view: "about", label: "About", icon: Info },
] as const;

const HISTORY_KEY = "sudoku-solver-history-v1";
const PREFERENCES_KEY = "sudoku-solver-preferences-v1";

const PIPELINE = [
 {icon:FileImage,title:"Input image",description:"Use the original uploaded photo."},
 {icon:Focus,title:"OpenCV & cell extraction",description:"Locate the board and rectify its cells."},
 {icon:ScanLine,title:"HOG + SVM",description:"Run the frozen primary recognizer."},
 {icon:Layers3,title:"Selective EasyOCR & Ink-OCR",description:"Review selected cells with conservative fusion."},
 {icon:CheckCircle2,title:"Human verification",description:"Review and confirm all 81 cells."},
 {icon:BrainCircuit,title:"MRV solver",description:"Check constraints and uniqueness."},
 {icon:Grid2X2,title:"Verified solution & explanation",description:"Show the real result and reasoning trace."},
];

function formatTime(milliseconds: number) {
  return milliseconds < 1000 ? `${Math.round(milliseconds)} ms` : `${(milliseconds / 1000).toFixed(2)} s`;
}

function displayDate(date: string) {
  return new Intl.DateTimeFormat("en", { month: "short", day: "numeric" }).format(new Date(date));
}

function MiniBoard({ board }: { board: Board }) {
  return <div className="mini-board" aria-hidden="true">
    {board.map((value, index) => <span key={index} className={value ? "filled" : ""} />)}
  </div>;
}

function SudokuGrid({ board, original, mistakes, evidence, variant = "standard", selected, reviewCells, highlightPeers = true, showConflicts = true, onSelect, onEdit }: {
  board: Board;
  mistakes?: number[];
  evidence?: number[];
  original?: Board;
  variant?: PuzzleVariant;
  selected?: number;
  reviewCells?: number[];
  highlightPeers?: boolean;
  showConflicts?: boolean;
  onSelect?: (index: number) => void;
  onEdit?: (index: number, value: number) => void;
}) {
  const cells = useRef<Array<HTMLButtonElement | null>>([]);

  function handleKey(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const row = Math.floor(index / 9);
    const column = index % 9;
    const destinations: Record<string, number> = {
      ArrowLeft: row * 9 + Math.max(0, column - 1),
      ArrowRight: row * 9 + Math.min(8, column + 1),
      ArrowUp: Math.max(0, row - 1) * 9 + column,
      ArrowDown: Math.min(8, row + 1) * 9 + column,
    };

    if (Object.hasOwn(destinations, event.key)) {
      event.preventDefault();
      cells.current[destinations[event.key]]?.focus();
      return;
    }
    if (/^[1-9]$/.test(event.key) || ["0", "Backspace", "Delete"].includes(event.key)) {
      event.preventDefault();
      onEdit?.(index, /^[1-9]$/.test(event.key) ? Number(event.key) : 0);
    }
  }

  return <div className="sudoku-board" role="group" aria-label={onEdit ? "Editable Sudoku grid" : "Sudoku grid"}>
    {board.map((value, index) => {
      const conflict = (showConflicts && value && !candidatesFor(board, index, variant).some((digit) => digit === value)) || mistakes?.includes(index);
      const needsReview = reviewCells?.includes(index);
      const classes = [
        "sudoku-cell", evidence?.includes(index) && "reason-evidence",
        (index % 9 === 2 || index % 9 === 5) && "box-right",
        (Math.floor(index / 9) === 2 || Math.floor(index / 9) === 5) && "box-bottom",
        selected === index && "selected",
        highlightPeers && selected !== undefined && selected !== index && isPeer(selected, index, variant) && "peer",
        needsReview && "review-cell",
        conflict && "conflict",
        value > 0 && original?.[index] === 0 && !onEdit && "placement",
      ].filter(Boolean).join(" ");
      const label = `Row ${Math.floor(index / 9) + 1}, column ${index % 9 + 1}, ${value || "empty"}${conflict ? ", duplicate" : ""}${needsReview ? ", review digit" : ""}`;

      return onSelect
        ? <button key={index} type="button" className={classes}
            ref={(element) => { cells.current[index] = element; }}
            tabIndex={selected === index ? 0 : -1} aria-label={label} aria-pressed={selected === index}
            onFocus={() => onSelect(index)} onClick={() => onSelect(index)}
            onKeyDown={(event) => handleKey(event, index)}>{value || ""}</button>
        : <span key={index} className={classes} aria-label={label}>{value || ""}</span>;
    })}
  </div>;
}

function SettingsDialog({ open, onClose, children }: { open: boolean; onClose: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (open) dialog.current?.showModal();
    else dialog.current?.close();
  }, [open]);

  return <dialog ref={dialog} className="settings-dialog" onCancel={onClose} aria-labelledby="settings-title">
    <div className="dialog-heading">
      <h2 id="settings-title">Settings</h2>
      <button className="icon-button" aria-label="Close settings" onClick={onClose}><X size={20} /></button>
    </div>
    {children}
  </dialog>;
}

export default function SudokuApp() {
  const [view, setView] = useState<View>("dashboard");
  const [board, setBoard] = useState<Board>([...EMPTY_BOARD]);
  const [difficulty, setDifficulty] = useState<PuzzleDifficulty>("Custom");
  const [selected, setSelected] = useState(0);
  const [mode, setMode] = useState<SolveMode>("smart");
  const [history, setHistory] = useState<SavedPuzzle[]>([]);
  const [result, setResult] = useState<SavedPuzzle | null>(null);
  const [stepIndex, setStepIndex] = useState(0);
  const [pending, setPending] = useState<"solve" | "upload" | null>(null);
  const [message, setMessage] = useState<{ text: string; type: "error" | "review" | "success"; from: "upload" | "solve" } | null>(null);
  const [imageOrigin, setImageOrigin] = useState<Recognition["engine"]>();
  const [variant, setVariant] = useState<PuzzleVariant>("standard");
  const [reviewCells, setReviewCells] = useState<number[]>([]);
  const [recognition, setRecognition] = useState<Recognition | null>(null);
  const [orientation, setOrientation] = useState<{ file: File; angle: number } | null>(null);
  const [previewImage, setPreviewImage] = useState<{ selection: NonNullable<typeof orientation>; url: string } | null>(null);
  const orientationUrl = previewImage?.selection === orientation ? previewImage?.url : null;
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewAttempt, retryPreview] = useState(0);
  const imageRequest = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!orientation) return;
    const selection = orientation;
    const controller = new AbortController();
    const form = new FormData();
    form.set("image", orientation.file);
    form.set("rotation", String(orientation.angle));
    let url: string | undefined;
    async function preview() {
      try {
        const response = await fetch("/api/orientation", { method: "POST", body: form, signal: controller.signal });
        if (!response.ok) throw new Error((await response.json()).error || "The preview is unavailable.");
        const image = await response.blob();
        if (controller.signal.aborted) return;
        url = URL.createObjectURL(image);
        setPreviewImage({ selection, url });
      } catch (error) {
        if (!controller.signal.aborted) setPreviewError(error instanceof Error ? error.message : "The preview is unavailable.");
      }
    }
    void preview();
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [orientation, previewAttempt]);

  function clearImageDraft() {
    if (imageRequest.current) {
      imageRequest.current.abort();
      imageRequest.current = null;
      awaitingRequest.current = false;
      setPending(current => current === "upload" ? null : current);
    }
    setOrientation(null);
    setPreviewImage(null);
    setPreviewError(null);
  }
  const [game,setGame]=useState<{givens:Board;answer:Board;level:Difficulty;started:number}|null>(null);
  const [checkGame,setCheckGame]=useState(false);
  function newGame(level:Difficulty) {
    const solved=solveLocally(PUZZLES[level],true);
    if (!solved) {setMessage({type:"error",from:"solve",text:"Game template could not be verified."});return;}
    const digits=[...DIGITS];
    for(let i=8;i>0;i--){const j=crypto.getRandomValues(new Uint32Array(1))[0]%(i+1);[digits[i],digits[j]]=[digits[j],digits[i]];}
    const map=[0,...digits],givens=PUZZLES[level].map(v=>map[v]),answer=solved.board.map(v=>map[v]);
    loadPuzzle(givens,level);setGame({givens,answer,level,started:performance.now()});setCheckGame(false);
  }

  const [confirmed, setConfirmed] = useState(false);
  const uploadStarted = useRef(0);
  const reviewStarted = useRef(0);
  const runEvidence = useRef<Record<string,unknown>|null>(null);
  function downloadEvidence(){if(!runEvidence.current)return;const url=URL.createObjectURL(new Blob([JSON.stringify(runEvidence.current,null,2)],{type:"application/json"}));const a=document.createElement("a");a.href=url;a.download=`sudoku-smoke-${Date.now()}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}

  const [dragging, setDragging] = useState(false);
  const [settings, setSettings] = useState(false);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [highlightPeers, setHighlightPeers] = useState(true);
  const [showConflicts, setShowConflicts] = useState(true);
  const fileInput = useRef<HTMLInputElement>(null);
  const dragDepth = useRef(0);
  const awaitingRequest = useRef(false);

  useEffect(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(HISTORY_KEY) ?? "[]");
      if (Array.isArray(saved)) {
        const puzzles: SavedPuzzle[] = saved.filter((item) => item && typeof item.id === "string"
          && isBoard(item.board) && isBoard(item.puzzle) && Array.isArray(item.steps)
          && Number.isFinite(item.elapsedMs) && Number.isFinite(Date.parse(item.date)));
        setHistory(puzzles);
      }
      const preferences = JSON.parse(localStorage.getItem(PREFERENCES_KEY) ?? "{}");
      if (preferences.theme === "light") setTheme("light");
      if (preferences.highlightPeers === false) setHighlightPeers(false);
      if (preferences.showConflicts === false) setShowConflicts(false);
    } catch {
      // The current puzzle and preferences are still usable if storage is unavailable.
    }
  }, []);

  function updatePreferences(next: { theme?: "dark" | "light"; highlightPeers?: boolean; showConflicts?: boolean }) {
    const preferences = { theme, highlightPeers, showConflicts, ...next };
    setTheme(preferences.theme);
    setHighlightPeers(preferences.highlightPeers);
    setShowConflicts(preferences.showConflicts);
    try {
      localStorage.setItem(PREFERENCES_KEY, JSON.stringify(preferences));
    } catch {
      // Preferences last for the current session when local storage is unavailable.
    }
  }

  function navigate(next: View) {
    if (view === next) return;
    setView(next);
    window.scrollTo(0, 0);
  }

  function loadPuzzle(puzzle: Board, level: PuzzleDifficulty) {
    clearImageDraft();
    setGame(null); setCheckGame(false);
    setBoard([...puzzle]);
    setDifficulty(level);
    setSelected(Math.max(0, puzzle.indexOf(0)));
    setReviewCells([]);
    setImageOrigin(undefined);
    setRecognition(null);
    setConfirmed(false);
    runEvidence.current=null; dragDepth.current=0;setDragging(false); if(fileInput.current)fileInput.current.value="";
    setVariant("standard");
    setMessage(null);
  }

  function setCell(index: number, value: number) {
    if (awaitingRequest.current || (mode === "classic" && game?.givens[index])) return;
    setBoard((previous) => previous.map((cell, cellIndex) => cellIndex === index ? value : cell));
    if (!game) setDifficulty("Custom");
    setConfirmed(false);
    setMessage(null);
  }

  function openResult(puzzle: SavedPuzzle) {
    setResult(puzzle);
    setStepIndex(0);
    navigate("solutions");
  }

  function saveSolution(solution: Solution, puzzle: Board, level: PuzzleDifficulty, recognitionEngine?: Recognition["engine"], automated?: boolean) {
    const solved: SavedPuzzle = {
      ...solution,
      id: Array.from(crypto.getRandomValues(new Uint32Array(4)), (value) => value.toString(16).padStart(8, "0")).join(""),
      puzzle, difficulty: level, machineBoard: recognition?.machineBoard ? [...recognition.machineBoard] : undefined,
      date: new Date().toISOString(), recognition: recognitionEngine, automated,
    };
    const updated = [solved, ...history];
    setHistory(updated);
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(updated));
    } catch {
      // The solution can still be viewed during this session.
    }
    openResult(solved);
  }

  async function solve() {
    if (awaitingRequest.current) return;
    if (mode === "smart" && (!confirmed || !board.some(Boolean))) { setMessage({type:"review",from:"solve",text:"Explicitly confirm all 81 cells before solving."}); return; }
    awaitingRequest.current = true;
    const puzzle = [...(mode === "classic" && game ? game.givens : board)];
    const solveStart=performance.now();
    setPending("solve");
    setMessage(null);
    try {
      const response = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ board: puzzle, mode, variant, user_confirmed: mode === "classic" ? !!game : confirmed, recognition_id: recognition?.recognitionId }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "The puzzle could not be solved.");
      if(runEvidence.current)runEvidence.current={...runEvidence.current,confirmed_grid:puzzle,user_confirmed:true,review_seconds:(solveStart-reviewStarted.current)/1000,solve_roundtrip_ms:performance.now()-solveStart,automatic_roundtrip_sum_ms:Number(runEvidence.current.recognition_roundtrip_ms)+performance.now()-solveStart,photo_to_answer_wall_ms:performance.now()-uploadStarted.current,solution:data};
      saveSolution(data as Solution, puzzle, difficulty, imageOrigin);
    } catch (error) {
      if(runEvidence.current)runEvidence.current={...runEvidence.current,solve_error:error instanceof Error?error.message:"Unknown solve error"};
      setMessage({ type: "error", from: "solve", text: error instanceof Error ? error.message : "The solver could not be reached." });
    } finally {
      awaitingRequest.current = false;
      setPending(null);
    }
  }

  async function uploadPuzzle(file?: File, useSample = false) {
    if ((!file && !useSample) || awaitingRequest.current) return;
    if (file && (!["image/jpeg", "image/png", "image/webp"].includes(file.type) || !file.size || file.size > 5 * 1024 * 1024)) {
      setMessage({ type: "error", from: "upload", text: "Choose a JPG, PNG, or WebP image no larger than 5 MB." });
      return;
    }
    loadPuzzle(EMPTY_BOARD, "Custom");
    setResult(null);
    if (file) {
      setOrientation({ file, angle: 0 });
      return;
    }
    const controller = new AbortController();
    imageRequest.current = controller;
    try {
      const sample = await fetch("/api/development-sample", { signal: controller.signal });
      if (!sample.ok) throw new Error("The sample image could not be loaded.");
      const image = await sample.blob();
      if (controller.signal.aborted) return;
      imageRequest.current = null;
      setOrientation({ file: new File([image], "sudoku-sample", { type: image.type }), angle: 0 });
    } catch (error) {
      if (!controller.signal.aborted) setMessage({
        type: "error", from: "upload", text: error instanceof Error ? error.message : "The sample is unavailable.",
      });
    }
  }

  function removeImage() {
    loadPuzzle(EMPTY_BOARD, "Custom");
    setResult(null);
  }

  function rotateImage(delta: number) {
    if (!orientation || pending) return;
    setPreviewImage(null);
    setPreviewError(null);
    setConfirmed(false);
    setResult(null);
    setOrientation({ ...orientation, angle: (orientation.angle + delta + 360) % 360 });
  }

  async function recognizeOrientedImage() {
    if (!orientation || !orientationUrl || awaitingRequest.current) return;
    const controller = new AbortController();
    imageRequest.current = controller;
    awaitingRequest.current = true;
    setPending("upload");
    setMessage(null);
    uploadStarted.current = performance.now();
    try {
      const form = new FormData();
      form.set("image", orientation.file);
      form.set("rotation", String(orientation.angle));
      const response = await fetch("/api/analyze", { method: "POST", body: form, signal: controller.signal });
      const data = await response.json();
      if (controller.signal.aborted) return;
      if (!response.ok) throw new Error(data.error || "The puzzle image could not be read.");
      const recognition = data.recognition as Recognition;
      loadPuzzle(recognition.board, "Custom");
      setImageOrigin(recognition.engine);
      setVariant(recognition.variant ?? "standard");
      setRecognition({...recognition, machineBoard:[...recognition.board]});
      reviewStarted.current=performance.now();runEvidence.current={schema_version:1,source:"real_stage7_backend",recognition_id:recognition.recognitionId,recognition,machine_grid:[...recognition.board],recognition_roundtrip_ms:reviewStarted.current-uploadStarted.current,user_confirmed:false};
      setReviewCells([...recognition.uncertain]);
      setSelected(recognition.uncertain[0] ?? Math.max(0, recognition.board.indexOf(0)));
      setMessage({type:"review",from:"upload",text:`${data.review} Recognition: ${formatTime(performance.now()-uploadStarted.current)}.`});
    } catch (error) {
      if (!controller.signal.aborted) setMessage({
        type: "error", from: "upload", text: error instanceof Error ? error.message : "The image service could not be reached.",
      });
    } finally {
      if (imageRequest.current === controller) {
        imageRequest.current = null;
        awaitingRequest.current = false;
        setPending(null);
      }
    }
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file && view === "dashboard") navigate("solver");
    void uploadPuzzle(file);
    event.target.value = "";
  }

  function handleDrop(event: DragEvent<HTMLButtonElement>) {
    event.preventDefault();
    dragDepth.current = 0;
    setDragging(false);
    void uploadPuzzle(event.dataTransfer.files[0]);
  }

  const pageLabel = NAVIGATION.find((item) => item.view === view)?.label;
  const activeStep = result?.explanationStatus === "complete" ? result.steps[stepIndex] : undefined;
  const allowedCandidates = board[selected] ? [] : candidatesFor(board, selected, variant);
  const imagesSolved = history.filter((puzzle) => puzzle.recognition).length;
  const stepsExplained = history.reduce((total, puzzle) => total + (puzzle.explanationStatus === "complete" ? puzzle.steps.length : 0), 0);
  const lastSolveTime = history.length ? formatTime(history[0].elapsedMs) : "—";

  const solver = <section className="panel solver-panel solver-studio" aria-label="Sudoku solving workspace">
    <header className="studio-header">
      <button className="secondary-button studio-back" onClick={() => navigate("dashboard")}><ArrowLeft size={16} /> Back</button>
      <div className="studio-mode segmented" role="group" aria-label="Solver mode">
        <button className={mode === "smart" ? "active" : ""} aria-pressed={mode === "smart"} disabled={!!pending} onClick={() => {if(mode === "smart")return;setMode("smart");loadPuzzle(EMPTY_BOARD,"Custom");}}><Sparkles size={15} /> Smart AI</button>
        <button className={mode === "classic" ? "active" : ""} aria-pressed={mode === "classic"} disabled={!!pending} onClick={() => {if(mode === "classic")return;setMode("classic");newGame("Easy");}}>Classic</button>
      </div>
    </header>
    <div className={`studio-layout ${mode === "classic" ? "classic-layout" : "smart-layout"}`}>
      <aside className="studio-import" aria-label="Puzzle import">
        <h2>{mode === "classic" ? "Classic Game" : "Upload Puzzle"}</h2>
        {mode === "smart" && <>
        <input ref={fileInput} type="file" accept="image/jpeg,image/png,image/webp" onChange={handleFileChange} hidden />
        {recognition ? <section className="detected-board-panel"><h3>Detected Sudoku Image</h3>
          <p>{recognition.geometryPath?.startsWith("observed_") ? "Adaptive Grid Recovery" : "Standard detector"}</p>
          {recognition.detectedBoardUrl ? <img src={recognition.detectedBoardUrl} alt="Actual detected board, perspective corrected from your photo" /> : <p>The board preview is unavailable for this saved response. No reconstructed image is substituted.</p>}
          <div className="image-actions"><button className="secondary-button" disabled={!!pending} onClick={()=>fileInput.current?.click()}>Change Image</button><button className="secondary-button" disabled={!!pending} onClick={removeImage}>Remove Image</button></div>
        </section> : orientation ? <section className="orientation-panel" aria-labelledby="orientation-heading">
          <h3 id="orientation-heading">Check image orientation</h3>
          {orientationUrl ? (
            <div className="orientation-preview">
              <img src={orientationUrl} alt="Image preview in recognition orientation" />
            </div>
          ) : (
            <p role={previewError ? "alert" : "status"}>{previewError || "Preparing preview…"}</p>
          )}
          <div className="orientation-rotation" role="group" aria-label="Rotate image">
            <button type="button" className="secondary-button" disabled={!!pending || !orientationUrl} onClick={() => rotateImage(-90)}>
              <RotateCcw size={15} /> <span>90° left</span>
            </button>
            <button type="button" className="secondary-button" disabled={!!pending || !orientationUrl} onClick={() => rotateImage(90)}>
              <RotateCw size={15} /> <span>90° right</span>
            </button>
          </div>
          {previewError && <button type="button" className="secondary-button" onClick={() => {setPreviewError(null); retryPreview(n => n+1);}}>Retry preview</button>}
          <button type="button" className="primary-button" disabled={!!pending || !orientationUrl} onClick={() => void recognizeOrientedImage()}>
            Confirm direction &amp; recognize
          </button>
          <button type="button" className="secondary-button" disabled={!!pending} onClick={() => fileInput.current?.click()}>
            Change image
          </button>
          <button type="button" className="text-button orientation-remove" onClick={removeImage}>Remove image</button>
          <p className="orientation-instructions">Direction confirmation does not confirm the 81 cells. Review the entire board after recognition.</p>
        </section> : <>
        <button type="button" className={`upload-zone studio-upload ${dragging ? "dragging" : ""}`} disabled={!!pending}
          onClick={() => fileInput.current?.click()}
          onDragOver={(event) => event.preventDefault()}
          onDragEnter={(event) => { event.preventDefault(); dragDepth.current++; setDragging(true); }}
          onDragLeave={() => { dragDepth.current = Math.max(0, dragDepth.current - 1); if (!dragDepth.current) setDragging(false); }}
          onDrop={handleDrop}>
          <span className="upload-icon"><CloudUpload size={36} strokeWidth={1.5} /></span>
          <span className="upload-copy"><strong>{pending === "upload" ? "Analyzing image…" : "Drag & drop image here"}</strong></span>
          <span className="upload-action">+ Upload Image</span>
          <span className="upload-formats">JPG, PNG, WebP · Up to 5 MB</span>
        </button>
        <button className="text-button studio-sample" disabled={!!pending} onClick={() => void uploadPuzzle(undefined, true)}><FileImage size={15} /> Try sample image</button>
        </>}
        </>}
        {mode === "classic" && <div className="studio-difficulty">
          <h3>Difficulty Level</h3>
          <div role="group" aria-label="Difficulty level" className="difficulty-options">
            {DIFFICULTIES.map((level) => <button key={level} disabled={!!pending} aria-pressed={difficulty === level}
              className={difficulty === level ? "active" : ""} onClick={() => mode === "classic" ? newGame(level) : loadPuzzle(PUZZLES[level], level)}>{level}</button>)}
          </div>
          {difficulty === "Custom" && <p className="custom-grid-label">Custom puzzle</p>}
        </div>}
      </aside>
      <div className="studio-grid">
        <SudokuGrid board={board} mistakes={checkGame && game ? board.flatMap((v,i)=>v && v!==game.answer[i] ? [i] : []) : []} variant={variant} selected={selected} reviewCells={reviewCells} highlightPeers={highlightPeers} showConflicts={showConflicts} onSelect={setSelected} onEdit={setCell} />
        <div className="studio-grid-caption"><span>{cellLabel(selected)} selected</span><span><Keyboard size={14} /> Use keys 1–9</span></div>
        {mode === "smart" && <CellAnalysis cell={recognition?.cells?.[selected]} current={board[selected]} index={selected} />}
        {recognition && <div className="recognition-review" aria-label="Recognition evidence">
          <details><summary>Original image and machine transcript</summary>
            <img src={recognition.displayUrl} alt="Actual uploaded image in display orientation" />
            <p>Machine transcript (unchanged):</p><code>{recognition.machineBoard?.join("")}</code>
          </details>
          <p>Marked cells are review priorities. Unmarked cells are not guaranteed correct.</p><button className="text-button" onClick={downloadEvidence}>Download run evidence</button>
        </div>}
      </div>
      <aside className="studio-controls" aria-label="Number controls">
        <div className="number-panel">
          <h3>Candidates</h3>
          <div className="number-pad" role="group" aria-label="Enter a number">
            {DIGITS.map((value) => <button key={value} aria-label={`Enter ${value}`} disabled={!!pending}
              className={allowedCandidates.includes(value) ? "possible" : ""} onClick={() => setCell(selected, value)}>{value}</button>)}
          </div>
          <button className="erase-button" disabled={!!pending} onClick={() => setCell(selected, 0)}><X size={14} /> Erase cell</button>
        </div>
        {mode === "classic" && game && <>
          <button className="secondary-button" disabled={!!pending} onClick={()=>newGame(game.level)}>New {game.level} game</button>
          <button className="secondary-button" onClick={()=>{setCheckGame(true);const wrong=board.filter((v,i)=>v && v!==game.answer[i]).length;setMessage({type:wrong?"error":board.every(Boolean)?"success":"review",from:"solve",text:wrong ? `${wrong} incorrect entries highlighted.` : board.every(Boolean) ? "You completed this Sudoku correctly!" : "No mistakes so far. Keep playing."});}}>Check my game</button>
          <p className="custom-grid-label">Given clues stay fixed. Reveal Solution shows the verified solution of the original game.</p>
        </>}
        {mode === "smart" && <label className="full-board-confirmation"><input type="checkbox" checked={confirmed} disabled={!!pending} onChange={event=>setConfirmed(event.target.checked)} /> I checked all 81 cells, including blanks.</label>}
        <button className="primary-button solve-button" disabled={!!pending || (mode === "smart" ? !confirmed || !board.some(Boolean) : !game)} onClick={solve}><Play size={15} fill="currentColor" /> {pending === "solve" ? "Solving…" : mode === "classic" ? "Reveal Solution" : "Solve Puzzle"}</button>
        <button className="secondary-button studio-clear" disabled={!!pending} onClick={() => {if(mode === "classic" && game){setBoard([...game.givens]);setConfirmed(false);setCheckGame(false);setMessage(null);}else loadPuzzle(EMPTY_BOARD,"Custom");}}><Trash2 size={18} /> Clear</button>
        <button className="secondary-button studio-settings" onClick={() => setSettings(true)}><Settings2 size={18} /> Settings</button>
      </aside>
    </div>
    {pending === "upload" ? (
      <p className="notice studio-notice" role="status">Detecting the grid and reading digits. No solving starts before your confirmation.</p>
    ) : message ? (
      <p className={`notice studio-notice ${message.type}`} role={message.type === "error" ? "alert" : "status"}>{message.text}</p>
    ) : orientation && (
      <p className="notice studio-notice review" role="status">Check image orientation, then confirm to start recognition. OCR has not started.</p>
    )}
  </section>;

  const archive = history.length ? <div className="archive-list">
    {history.map((puzzle) => <button className="archive-item" key={puzzle.id} onClick={() => openResult(puzzle)}>
      <MiniBoard board={puzzle.puzzle} />
      <span><strong>{puzzle.difficulty} puzzle</strong><small>{displayDate(puzzle.date)} · {puzzle.steps.length} placements</small></span>
      <span className="archive-time">{formatTime(puzzle.elapsedMs)}</span><ChevronRight size={17} />
    </button>)}
  </div> : <div className="empty-state"><History size={30} /><h2>No solutions yet</h2><p>Solve a puzzle to start your history.</p><button className="primary-button" onClick={() => navigate("solver")}><Play size={15} /> Open solver</button></div>;

  return <div className="app-shell" data-theme={theme}>
    <aside className="sidebar" aria-label="Workspace sidebar">
      <button className="brand" onClick={() => navigate("dashboard")} aria-label="Sudoku Solver AI dashboard">
        <span className="brand-icon"><BrainCircuit size={27} strokeWidth={1.8} /></span>
        <span><strong>Sudoku Solver <b>AI</b></strong><small>PUZZLE WORKSPACE</small></span>
      </button>
      <p className="sidebar-label">Workspace</p>
      <nav className="main-nav" aria-label="Main navigation">
        {NAVIGATION.map(({ view: target, label, icon: Icon }) => <button key={target}
          className={target === view ? "active" : ""} aria-label={label} aria-current={target === view ? "page" : undefined} onClick={() => navigate(target)}>
          <Icon size={18} strokeWidth={1.8} /><span>{label}</span>
        </button>)}
      </nav>
      <div className="sidebar-bottom">
        <button className="sidebar-settings" aria-label="Settings" onClick={() => setSettings(true)}><Settings2 size={18} /> <span>Settings</span></button>
        <div className="sidebar-status"><span className="status-dot" /><div><strong>Workspace ready</strong><small>Local solver available</small></div></div>
      </div>
    </aside>

    <div className="workspace">
      <header className="topbar">
        <div className="breadcrumbs"><span>Workspace</span><ChevronRight size={14} /><strong>{pageLabel}</strong></div>
        <button className="icon-button theme-button" aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"} onClick={() => updatePreferences({ theme: theme === "dark" ? "light" : "dark" })}>
          {theme === "dark" ? <Moon size={17} /> : <Sun size={17} />}
        </button>
      </header>

      <main className={`main-content view-${view}`}>
        {view === "dashboard" && <>
          <div className="page-heading"><h1>Dashboard</h1><p>Challenge 11 · Vision-Based Logical Puzzle Solving</p></div>
          <div className="dashboard-layout">
            <div className="overview-column">
              <section className="panel hero">
                <div className="hero-visual" aria-hidden="true" />
                <div className="hero-copy">
                  <h2>Sudoku<br />Solver <em>AI</em></h2>
                  <p className="hero-lead">From puzzle image to solution.</p>
                  <p className="hero-description">Upload a photo of a Sudoku grid. The system reads the clues. Review and confirm the table, then solve it.</p>
                  <button className="primary-button" onClick={() => navigate("solver")}><Play size={18} fill="currentColor" /> Start Solving</button>
                </div>
              </section>

              <div className="stats-strip" aria-label="Puzzle statistics">
                {[
                  { label: "Puzzles solved", value: history.length, icon: Trophy, color: "gold" },
                  { label: "Images solved", value: imagesSolved, icon: ScanLine, color: "aqua" },
                  { label: "Last solve time", value: lastSolveTime, icon: Clock3, color: "blue" },
                  { label: "Steps explained", value: stepsExplained, icon: Layers3, color: "purple" },
                ].map(({ label, value, icon: Icon, color }) => <div className="panel stat-card" key={label}>
                  <span className={`stat-icon ${color}`}><Icon size={16} /></span><strong>{value}</strong><small>{label}</small>
                </div>)}
              </div>

              <section className="panel recent-panel">
                <div className="recent-header">
                  <div className="section-title"><span className="section-icon"><History size={17} /></span><h2>{history.length ? "Recent Puzzles" : "Sample Puzzles"}</h2></div>
                  <button className="text-button" onClick={() => navigate("solutions")}>View history <ArrowRight size={15} /></button>
                </div>
                <div className="recent-grid">
                  {history.length ? history.slice(0, 3).map((puzzle) => <button key={puzzle.id} className="recent-item" onClick={() => openResult(puzzle)}>
                    <MiniBoard board={puzzle.puzzle} /><span><strong>{puzzle.difficulty}</strong><small>{displayDate(puzzle.date)}</small></span>
                  </button>) : DIFFICULTIES.map((level) => <button key={level} className="recent-item" disabled={!!pending}
                    onClick={() => { setMode("classic"); newGame(level); navigate("solver"); }}>
                    <MiniBoard board={PUZZLES[level]} /><span><strong>{level}</strong><small>Try puzzle</small></span>
                  </button>)}
                </div>
              </section>
            </div>
          </div>
        </>}

        {view === "solver" && <>
          <div className="page-heading"><h1>Solve Sudoku</h1><p>Upload a printed Sudoku, review every cell, then confirm and solve. You can also enter clues manually.</p></div>
          {solver}
        </>}

        {view === "solutions" && <>
          <div className="page-heading"><h1>Solutions</h1><p>Review your solved puzzles and their results.</p></div>
          {result && <section className="panel result-panel">
            <div className="result-copy">
              <div className="victory-art" role="img" aria-label="Golden winner trophy on a burgundy podium" />
              <h2>Puzzle Solved! <CheckCircle2 size={24} /></h2>
              <p>{result.automated
                ? "The image was read automatically and the completed grid was verified."
                : "The completed grid satisfies the row, column, and box constraints."}</p>
              <div className="result-actions">
                <button className="primary-button" onClick={() => navigate("explanation")}><BrainCircuit size={17} /> View Explanation</button>
                <button className="secondary-button" disabled={!!pending} onClick={() => {
                  const index = result.difficulty === "Custom" ? -1 : DIFFICULTIES.indexOf(result.difficulty);
                  const next = DIFFICULTIES[(index + 1) % DIFFICULTIES.length];
                  mode === "classic" ? newGame(next) : loadPuzzle(PUZZLES[next], next);
                  navigate("solver");
                }}><Grid2X2 size={16} /> Try Another Puzzle</button>
              </div>
            </div>
            <div className="result-grid">
              <SudokuGrid variant={result.variant} board={result.board} original={result.puzzle} />
              <div className="result-legend"><span>Confirmed clues</span><span>Solved cells</span></div>{runEvidence.current && runEvidence.current.recognition_id===result.recognitionId && <button className="text-button" onClick={downloadEvidence}>Download run evidence</button>}<details><summary>Initial confirmed table and machine transcript</summary><SudokuGrid board={result.puzzle} />{result.machineBoard && <code>{result.machineBoard.join("")}</code>}</details>
              {result.renderingUrl && <details className="backend-render"><summary>Verified backend output image</summary><img src={result.renderingUrl} alt="Actual backend render: confirmed clues black, solved additions green" /></details>}
            </div>
            <aside className="performance-panel" aria-label="Performance stats">
              <h3>Performance Stats</h3>
              <div className="performance-item"><span className="performance-icon time"><Clock3 size={23} /></span><div><strong>{formatTime(result.elapsedMs)}</strong><small>Solve time</small></div></div>
              <div className="performance-item"><span className="performance-icon verified"><CheckCircle2 size={23} /></span><div><strong>Verified</strong><small>Sudoku constraints</small></div></div>
              <div className="performance-item"><span className="performance-icon steps"><Layers3 size={23} /></span><div><strong>{result.steps.length}</strong><small>Placements</small></div></div>
              <div className="performance-item"><span className="performance-icon clues"><Grid2X2 size={23} /></span><div><strong>{result.puzzle.filter(Boolean).length}</strong><small>Original clues</small></div></div>
              <p className="performance-engine">{result.engine === "local" ? "Local solver (history)" : "Connected backend"} · Standard Sudoku{result.recognition ? " · Image input" : ""}</p>
            </aside>
          </section>}
          <details className="panel archive-panel solution-history"><summary>Puzzle history <span>{history.length} solved</span></summary>{archive}</details>
        </>}

        {view === "explanation" && <>
          <div className="page-heading"><h1>AI Explanation</h1><p>Follow each placement in the solved grid.</p></div>
          {result ? <section className="panel explanation-panel reasoning-workspace">
            <div className="explanation-copy">
              <button className="text-button" onClick={() => navigate("solutions")}><ArrowLeft size={16} /> Back to solution</button>
              <h2>Solution steps</h2>
              {activeStep ? <>
                <p className="reasoning-count">Step {stepIndex + 1} of {result.steps.length}</p>
                <ol className="reasoning-timeline" aria-label="Solution placements">
                  {result.steps.slice(Math.max(0, Math.min(stepIndex - 2, result.steps.length - 5)), Math.max(5, Math.min(stepIndex + 3, result.steps.length))).map((step, offset) => {
                    const index = Math.max(0, Math.min(stepIndex - 2, result.steps.length - 5)) + offset;
                    return <li key={index}>
                      <button className={index === stepIndex ? "current" : ""} aria-current={index === stepIndex ? "step" : undefined} onClick={() => setStepIndex(index)}>
                        <span className="timeline-marker">{index < stepIndex ? <Check size={13} /> : index + 1}</span>
                        <span><strong>{step.title}</strong><small>{cellLabel(step.index)} = {step.value}</small></span>
                      </button>
                    </li>;
                  })}
                </ol>
                <p className="reasoning-method">{result.engine === "model" ? "Model solution placements" : "Naked Single · Hidden Single · Explicit MRV search"}</p>
              </> : <p>No verified steps are available for this historical or complete input. Re-solve the initial table to obtain a trace.</p>}
            </div>
            <div className="reasoning-grid">
              <SudokuGrid evidence={Object.values(activeStep?.excluded_by_cells??{}).flat()} variant={result.variant} original={result.puzzle} selected={activeStep?.index} board={activeStep
                ? result.steps.slice(0, stepIndex + 1).reduce((grid, step) => { grid[step.index] = step.value; return grid; }, [...result.puzzle])
                : result.board} />
              <div className="result-legend"><span>Original clues</span><span>Solved cells</span></div>
            </div>
            <aside className="choice-panel" aria-labelledby="choice-title">
              <div className="choice-heading">
                <h2 id="choice-title">Why this choice?</h2>
                <div className="question-art" role="img" aria-label="Sudoku jigsaw pieces forming a question mark" />
              </div>
              <div className="choice-content">
              {activeStep && <div className="step-value"><span>{cellLabel(activeStep.index)}</span><strong>{activeStep.value}</strong></div>}
{activeStep?.candidates && <p>Legal candidates: {activeStep.candidates.join(", ")}</p>}
{activeStep?.excluded_by_cells && <ul>{Object.entries(activeStep.excluded_by_cells).map(([d,indices])=><li key={d}>{d} excluded by {indices.map(cellLabel).join(", ")}</li>)}</ul>}
{activeStep?.failed_search_trials?.length ? <p>Failed earlier trials: {activeStep.failed_search_trials.join(", ")}. This is search, not a forced deduction.</p> : null}
              <p aria-live="polite">{activeStep?.detail ?? "The completed grid has no repeated numbers in any row, column, or 3 × 3 box."}</p>
              </div>
            </aside>
              <nav className="explanation-controls" aria-label="Solution step navigation">
                <button className="secondary-button" disabled={!stepIndex || !activeStep} onClick={() => setStepIndex(stepIndex - 1)}><ChevronLeft size={15} /> Previous</button>
                <span aria-live="polite">{activeStep ? `Step ${stepIndex + 1} of ${result.steps.length}` : 'No verified steps'}</span>
                <button className="primary-button" disabled={!activeStep || stepIndex >= result.steps.length - 1} onClick={() => setStepIndex(stepIndex + 1)}>Next <ChevronRight size={15} /></button>
              </nav>
          </section> : <section className="panel empty-state"><div className="question-art" role="img" aria-label="Sudoku jigsaw pieces forming a question mark" /><h2>No explanation yet</h2><p>Solve a puzzle to explore the choices behind its solution.</p><button className="primary-button" onClick={() => navigate("solver")}><Play size={15} /> Open solver</button></section>}
        </>}
        {view === "about" && <>
          <div className="page-heading">
            <h1>About</h1>
            <p>Challenge 11 · Vision-Based Logical Puzzle Solving</p>
          </div>
          <article className="panel about-panel intelligence-about" aria-labelledby="about-title">
            <div className="intelligence-intro">
              <div>
                <h2 id="about-title">The intelligence<br />behind it.</h2>
                <p>From seeing the clues to understanding the rules, Sudoku Solver AI brings visual recognition and logical search into one workspace.</p>
              </div>
              <div className="brain-art about-brain" role="img" aria-label="Brain illustration in cream and burgundy" />
            </div>
            <div className="algorithm-grid">
              <section><h3>OpenCV</h3><p>Confirm the image orientation, then detect the board and extract its cells. Adaptive Grid Recovery can use visible internal lines when standard detection finds no grid.</p></section>
              <section><h3>HOG + SVM</h3><p>The primary digit recognizer, running on CPU.</p></section>
              <section><h3>EasyOCR & Group-based Fusion</h3><p>Selective backup recognition with conservative decisions. Review all 81 cells before solving.</p></section>
              <section><h3>MRV & Backtracking</h3><p>Verify uniqueness and explain real deductions and search steps.</p></section>
            </div>
            <div className="about-facts"><span>12,000 synthetic images</span><span>972,000 labeled cells</span><span>CPU-only</span><span>Human-in-the-loop</span><span>Step-by-step explanations</span></div>
            <p className="about-pipeline">Image → OpenCV & cells → HOG + SVM → Selective EasyOCR & Ink-OCR → Human verification → MRV → Verified solution & explanation</p>
            <p>Standard 9×9 Sudoku with printed digits. Always review all 81 cells before solving an image.</p>
          </article>
          <details className="panel pipeline-panel solution-history project-pipeline" aria-labelledby="pipeline-title">
            <summary id="pipeline-title">Image-to-solution pipeline <span>7 stages</span></summary>
            <ol className="pipeline-list">
              {PIPELINE.map(({ icon: Icon, title, description }) => <li key={title}>
                <Icon size={17} /><strong>{title}</strong><span>{description}</span>
              </li>)}
            </ol>
          </details>
        </>}
      </main>
      <footer className="workspace-footer">
        <span><BrainCircuit size={15} /> Sudoku Solver AI</span><span><CheckCircle2 size={14} /> {history.length ? `${history.length} solved ${history.length === 1 ? "puzzle" : "puzzles"}` : "Puzzle workspace"}</span>
      </footer>
    </div>

    <SettingsDialog open={settings} onClose={() => setSettings(false)}>
      <label className="preference"><span><strong>Highlight related cells</strong><small>Shade the selected row, column, and box.</small></span><input type="checkbox" checked={highlightPeers} onChange={(event) => updatePreferences({ highlightPeers: event.target.checked })} /></label>
      <label className="preference"><span><strong>Highlight duplicates</strong><small>Mark conflicting numbers in the grid.</small></span><input type="checkbox" checked={showConflicts} onChange={(event) => updatePreferences({ showConflicts: event.target.checked })} /></label>
      <button className="primary-button" onClick={() => setSettings(false)}><Check size={16} /> Done</button>
    </SettingsDialog>
  </div>;
}
