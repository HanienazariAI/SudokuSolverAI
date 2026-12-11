import {test} from 'node:test';import assert from 'node:assert/strict';
import {PUZZLES,solveLocally,hasConflicts} from '../lib/sudoku.ts';
test('all three game templates have unique solutions; digit relabeling preserves validity',()=>{
 for(const [level,puzzle] of Object.entries(PUZZLES)){
  const before=[...puzzle],r=solveLocally(puzzle,true);assert.ok(r,level);assert.equal(hasConflicts(r.board),false);assert.deepEqual(puzzle,before);
  const map=[0,9,8,7,6,5,4,3,2,1],p=puzzle.map(v=>map[v]),answer=r.board.map(v=>map[v]);
  assert.deepEqual(solveLocally(p,true).board,answer);assert.equal(hasConflicts(answer),false);
 }
});
