import {test} from 'node:test';import assert from 'node:assert/strict';import {readFileSync} from 'node:fs';
import {agreement,decisionText,routeText} from '../lib/cell-analysis.ts';
const ui=readFileSync(new URL('../app/sudoku-app.tsx',import.meta.url),'utf8');
test('Smart starts empty, clears recognition/confirmation and rules are removed',()=>{
 assert.match(ui,/useState<Board>\(\[\.\.\.EMPTY_BOARD\]\)/);assert.doesNotMatch(ui,/Puzzle rules|variant-select|Diagonal Sudoku \(X\).*option/);
 const clear=ui.slice(ui.indexOf('function loadPuzzle'),ui.indexOf('function setCell'));for(const x of ['setRecognition(null)','setReviewCells([])','setConfirmed(false)','runEvidence.current=null'])assert.ok(clear.includes(x));
});
test('Classic and Smart controls are conditionally distinct',()=>{
 assert.match(ui,/mode === "smart" && <>/);assert.match(ui,/mode === "classic" && <div className="studio-difficulty"/);
 assert.match(ui,/mode === "smart" && <label className="full-board-confirmation"/);assert.match(ui,/Reveal Solution/);
 assert.match(ui,/loadPuzzle\(EMPTY_BOARD,"Custom"\)/);
});
test('cell analysis never manufactures backup predictions',()=>{
 assert.match(agreement(3,6),/disagree/);assert.equal(agreement(3,3),'Models agree');assert.match(agreement(3,null),/Not evaluated/);assert.match(agreement(3,undefined),/Not evaluated/);assert.match(agreement(3,-1),/Invalid/);
 assert.match(decisionText.new_conflict_reject,/conflict/);assert.ok(routeText.blank_with_ink);
});
