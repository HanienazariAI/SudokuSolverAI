import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {flatten,validBoard,solveBody,assetURL,verifyMasks,outcomeMessage} from '../lib/stage7-contract.ts';
const puzzle=[...'530070000600195000098000060800060003400803001700020006060000280000419005000080079'].map(Number);
const answer=[...'534678912672195348198342567859761423426853791713924856961537284287419635345286179'].map(Number);
const matrix=x=>Array.from({length:9},(_,i)=>x.slice(i*9,i*9+9));
test('confirmation is explicit and mandatory, never implied by valid grid',()=>{
  for(const value of [false,undefined,1,'true',null]) assert.throws(()=>solveBody(puzzle,value));
  assert.equal(solveBody(puzzle,true).user_confirmed,true);
});
test('all81 positions are independently editable; machine input stays unchanged',()=>{
  const machine=[...puzzle], original=[...machine];
  for(let i=0;i<81;i++){
    const edit=[...machine];edit[i]=(edit[i]+1)%10;
    const request=solveBody(edit,true,'a'.repeat(32));assert.equal(request.confirmed_grid.flat()[i],edit[i]);
    edit[i]=9;assert.notEqual(request.confirmed_grid,edit);
  }
  assert.deepEqual(machine,original);
});
test('strict grid and recognition identity',()=>{
  for(const value of [Array(81).fill(true),Array(81).fill(null),Array(80).fill(0),Array(81).fill(10)]) assert.equal(validBoard(value),false);
  assert.throws(()=>flatten(puzzle));assert.deepEqual(flatten(matrix(puzzle)),puzzle);
  assert.throws(()=>solveBody(puzzle,true,'../../oldproject'));
});
test('backend asset links cannot inject a URL or filesystem path',()=>{
  const detected='/api/v1/sudoku/recognitions/'+'a'.repeat(32)+'/assets/detected.png';
  assert.equal(assetURL(detected),detected.replace('/api/v1/sudoku','/api/backend-assets'));
  const p='/api/v1/sudoku/recognitions/'+'a'.repeat(32)+'/assets/cell-80.png';
  assert.equal(assetURL(p),p.replace('/api/v1/sudoku','/api/backend-assets'));
  for(const bad of ['file:///E:/secret','https://example.com/image.png',p+'/../../x',p.replace('cell-80','../secret')]) assert.throws(()=>assetURL(bad));
});
test('black givens and green additions masks bind to confirmed grid',()=>{
  const g=matrix(puzzle.map(Boolean)), f=matrix(puzzle.map(v=>!v));
  const masks=verifyMasks(puzzle,answer,g,f);assert.equal(masks.givenMask[0],true);assert.equal(masks.filledMask[2],true);
  const changed=[...answer];changed[0]=4;assert.throws(()=>verifyMasks(puzzle,changed,g,f));
  const wrong=matrix(Array(81).fill(false));assert.throws(()=>verifyMasks(puzzle,answer,wrong,f));
});
test('invalid geometry/solver outcomes have distinct user messages',()=>{
  const statuses=['uncertain','ambiguous','not_found','invalid_input','invalid_geometry','conflicts','no_solution','multiple_solutions','timeout'];
  assert.equal(new Set(statuses.map(outcomeMessage)).size,statuses.length);
});
test('recognition route cannot solve or use OCR resolution/fallback',()=>{
  const route=readFileSync(new URL('../app/api/analyze/route.ts',import.meta.url),'utf8');
  assert.doesNotMatch(route,/solvePuzzle|solveLocally|resolveRecognition|data\.solution/);
  const adapter=readFileSync(new URL('../lib/model.ts',import.meta.url),'utf8');assert.doesNotMatch(adapter,/recognizeLocally|solveLocally|\.\.\/vision/);
});
test('UI confirmation resets on edits; upload never auto-solves',()=>{
  const ui=readFileSync(new URL('../app/sudoku-app.tsx',import.meta.url),'utf8');
  const edit=ui.slice(ui.indexOf('function setCell'),ui.indexOf('function openResult'));
  assert.match(edit,/setConfirmed\(false\)/);
  const upload=ui.slice(ui.indexOf('async function uploadPuzzle'),ui.indexOf('function handleFileChange'));
  assert.doesNotMatch(upload,/saveSolution|data\.solution/);
  assert.match(ui,/!confirmed \|\| !board.some\(Boolean\)/);
  assert.match(ui,/I checked all 81 cells, including blanks/);
  assert.match(ui,/machineBoard:\[\.\.\.recognition\.board\]/);
});
